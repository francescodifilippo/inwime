"""Row parallelism of the Percorso additivo (#43, ADR 0002): Python threads over C leaf kernels.

The Coordinatore stays in Python and so does the partition. `RowParallel` owns `threads - 1`
worker threads; a call is split into disjoint ranges, the caller's thread runs the first one,
the workers the others, and the call returns only when every range has finished. ctypes
releases the GIL around each kernel call, so the native ranges run at the same time.

- `linear`: the rows of a weight tile, split at row boundaries (the first and the last row of a
  tile may be partial, as in a sequential call). Each output element is written by one range
  only, with the accumulation order of one thread: no concurrent reduction.
- `attention`: (head, positions) units, each a call on one query head and its KV head over a
  range of positions, grouped into ranges of balanced causal cost (position t costs t+1).
- BF16 expansion (the `math_backend` of the Gestore delle regioni): disjoint element ranges.

Bits: every output element is computed by the same kernel, from the same inputs, in the same
order as in one call on one thread, so the outputs do not depend on the number of threads.
Status: the first range, in row order (head order for attention), that does not return OK gives
the status of the call; an exception is raised again after every range has finished, the first
one in range order. A nonfinite output gives the status one call gives, but not its output bytes:
the other ranges went on. The runtime publishes nothing after an error.
Cancellation: every range reads the same flag at the kernel's declared frequency.

Buffer budget: no arena of its own. The ranges share the session's arenas, all in its memory
plan: the weight tile they read (in the Motore 2^21 elements, a 16 MiB FP64 tile and 4 MiB of
BF16 staging, `engine.ADDITIVE_TILE_ELEMENTS`) and the activations they write. A call allocates
O(threads) small Python objects (views, queue entries). Thread stacks are the interpreter's
default, reserved virtually and counted in the peak RSS as far as they are touched.

Small calls are not split: a call is cut into at most `work / min_work` ranges, `work` being its
multiply-adds (`elements / min_expand` for the expansion), so that dispatching a range (tens of
microseconds to wake a thread, measured on the certified host) stays small against its work.
"""
import os
import queue
import threading

from . import ops as operators

DEFAULT_MIN_WORK = 1 << 20        # multiply-adds per range of linear and attention, at least
DEFAULT_MIN_EXPAND = 1 << 17      # BF16 elements per range of the expansion, at least
MAX_DEFAULT_THREADS = 8           # the ADR 0002 knee on the certified host


def default_threads():
    """The CPUs this process may run on, at most MAX_DEFAULT_THREADS."""
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    return max(1, min(MAX_DEFAULT_THREADS, available))


def valid_threads(threads):
    if type(threads) is not int or threads < 1:
        raise ValueError('the number of threads must be a positive integer, not %r' % (threads,))
    return threads


def _first_failure(codes):
    return next((code for code in codes if code != operators.OK), operators.OK)


class RowParallel:
    def __init__(self, threads, *, min_work=DEFAULT_MIN_WORK, min_expand=DEFAULT_MIN_EXPAND):
        """`min_work`: multiply-adds per range, at least; `min_expand`: elements per range of the
        expansion, at least. 0 splits every call as far as its rows allow (tests, gate)."""
        self.threads = valid_threads(threads)
        for value in (min_work, min_expand):
            if type(value) is not int or value < 0:
                raise ValueError('min_work and min_expand must be nonnegative integers')
        self.min_work, self.min_expand = min_work, min_expand
        # One inbox per worker and one shared outbox: C-level queues, cheaper than futures.
        self._inboxes = [queue.SimpleQueue() for _ in range(threads-1)]
        self._outbox = queue.SimpleQueue()
        self._lock = threading.Lock()         # one call at a time owns the workers
        self._workers = [threading.Thread(target=self._serve, args=(inbox,), daemon=True,
                                          name='inwime-rows-%d' % (k+1))
                         for k, inbox in enumerate(self._inboxes)]
        self.closed = False
        for worker in self._workers:
            worker.start()

    def _serve(self, inbox):
        while True:
            index, task = inbox.get()
            if task is None:
                return
            try:
                self._outbox.put((index, task(), None))
            except BaseException as error:
                self._outbox.put((index, None, error))

    def parts(self, work, limit, minimum=None):
        """How many ranges a call of `work` units, divisible into `limit` at most, is cut into."""
        minimum = self.min_work if minimum is None else minimum
        by_work = work//minimum if minimum else work
        return max(1, min(self.threads, limit, by_work))

    def run(self, tasks):
        """Run the callables, the first on this thread; return their results once all are done."""
        if len(tasks) == 1:
            return [tasks[0]()]
        if len(tasks) > self.threads:
            raise ValueError('more ranges than threads')
        results, errors = [None]*len(tasks), [None]*len(tasks)
        with self._lock:
            if self.closed:
                raise RuntimeError('closed RowParallel')
            for index in range(1, len(tasks)):
                self._inboxes[index-1].put((index, tasks[index]))
            try:
                results[0] = tasks[0]()
            except BaseException as error:
                errors[0] = error
            # Every range reports before the call returns, even if this thread is interrupted
            # meanwhile: no range is still writing, and no stale report is left for the next call.
            pending, interrupted = len(tasks)-1, None
            while pending:
                try:
                    index, result, error = self._outbox.get()
                except BaseException as error:
                    interrupted = interrupted or error
                    continue
                results[index], errors[index] = result, error
                pending -= 1
        if interrupted is not None:
            raise interrupted
        first = next((error for error in errors if error is not None), None)
        if first is not None:
            raise first
        return results

    def operators(self, ops):
        """Operator name -> implementation, with `linear` and `attention` split across threads."""
        out = dict(ops)
        if 'linear' in out:
            out['linear'] = ParallelLinear(self, out['linear'])
        if 'attention' in out:
            out['attention'] = ParallelAttention(self, out['attention'])
        return out

    def math(self, backend):
        """A math backend whose BF16 expansion is split across threads; the rest is `backend`."""
        return ParallelMath(self, backend)

    def close(self):
        with self._lock:
            if self.closed:
                return
            self.closed = True
            for inbox in self._inboxes:
                inbox.put((0, None))
        for worker in self._workers:
            worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Split:
    """An implementation of `base` whose calls `RowParallel` splits; same name, same bits."""

    def __init__(self, parallel, base):
        self.parallel, self.base, self.name = parallel, base, base.name

    def _run(self, tasks):
        return _first_failure(self.parallel.run(tasks))


def _nonnegative(*values):
    return all(type(v) is int and v >= 0 for v in values)


class ParallelLinear(_Split):
    def _edges(self, count, positions, columns, start, ys):
        """Range edges within the tile, or None to keep the call whole: an invalid call (the base
        reports it), work too small, or rows of different positions that overlap (0 < ys <= the
        last row), where disjoint rows would not mean disjoint outputs."""
        if not _nonnegative(count, positions, columns, start, ys) or not (count and positions and columns):
            return None
        first, last = start//columns, (start+count-1)//columns
        if positions > 1 and 0 < ys <= last:
            return None
        rows = last-first+1
        parts = self.parallel.parts(count*positions, rows)
        if parts == 1:
            return None
        # Range k: rows first + rows*k//parts onwards; its elements, relative to the tile.
        return [0] + [(first+rows*k//parts)*columns-start for k in range(1, parts)] + [count]

    def linear(self, w, count, x, xo, xs, y, yo, ys, positions, columns, start, cancel):
        base, edges = self.base, self._edges(count, positions, columns, start, ys)
        if edges is None:
            return base.linear(w, count, x, xo, xs, y, yo, ys, positions, columns, start, cancel)
        view = memoryview(w)

        def task(a, b):
            return lambda: base.linear(view[a:b], b-a, x, xo, xs, y, yo, ys, positions, columns,
                                       start+a, cancel)
        return self._run([task(a, b) for a, b in zip(edges, edges[1:])])


def _balanced(costs, parts):
    """Cut `costs` into at most `parts` contiguous ranges of similar total: the range edges."""
    total, edges, acc = sum(costs), [0], 0
    for i, cost in enumerate(costs[:-1]):
        acc += cost
        if acc*parts >= total*len(edges) and len(edges) < parts:
            edges.append(i+1)
    return edges+[len(costs)]


class ParallelAttention(_Split):
    def _units(self, positions, first, heads, kv_heads, dim, qs, kvs, out_stride):
        """Per range, its (head, first position, end position) units; None to keep the call whole:
        an invalid call, work too small, or output rows of different positions that overlap."""
        if (not _nonnegative(qs, positions, first, kvs, heads, kv_heads, dim, out_stride)
                or operators.bad_attention(heads, kv_heads, dim) or not positions or not heads
                or positions > 1 and out_stride < heads*dim):
            return None
        costs = [first+p+1 for p in range(positions)]
        parts = self.parallel.parts(3*dim*heads*sum(costs), heads*positions)
        if parts == 1:
            return None
        # Positions cut so that heads x chunks gives every range at least one unit.
        chunks = _balanced(costs, min(positions, -(-parts//heads)))
        units = [(head, a, b) for head in range(heads) for a, b in zip(chunks, chunks[1:])]
        edges = _balanced([sum(costs[a:b]) for _, a, b in units], parts)
        return [units[a:b] for a, b in zip(edges, edges[1:])]

    def attention(self, q, qo, qs, positions, first, kv, ko, vo, kvs, heads, kv_heads, dim,
                  out, oo, out_stride, cancel):
        base = self.base
        ranges = self._units(positions, first, heads, kv_heads, dim, qs, kvs, out_stride)
        if ranges is None:
            return base.attention(q, qo, qs, positions, first, kv, ko, vo, kvs, heads, kv_heads, dim,
                                  out, oo, out_stride, cancel)
        group = heads//kv_heads

        def task(units):
            def run():
                for head, a, b in units:
                    kh = head//group
                    code = base.attention(q, qo+a*qs+head*dim, qs, b-a, first+a, kv, ko+kh*dim,
                                          vo+kh*dim, kvs, 1, 1, dim, out, oo+a*out_stride+head*dim,
                                          out_stride, cancel)
                    if code != operators.OK:
                        return code
                return operators.OK
            return run
        return self._run([task(units) for units in ranges])


class ParallelMath(_Split):
    def __getattr__(self, name):          # linear, fill: the base backend's
        return getattr(self.base, name)

    def expand(self, raw, count, destination, offset=0):
        parts = (self.parallel.parts(count, count, self.parallel.min_expand)
                 if type(count) is int and count > 0 else 1)
        if parts == 1:
            return self.base.expand(raw, count, destination, offset)
        view, edges = memoryview(raw), [count*k//parts for k in range(parts+1)]

        def task(a, b):
            return lambda: self.base.expand(view[2*a:2*b], b-a, destination, offset+a)
        self.parallel.run([task(a, b) for a, b in zip(edges, edges[1:])])
