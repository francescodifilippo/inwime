"""Seam 3 of spec #32 for #41: the additive runtime's prefill/decode against the Percorso congelato.

The Percorso additivo prefills in blocks of positions and calls the operators of `inwime.ops`
(native C or their Python reference). Where the frozen `Qwen2Runtime` accepts the Checkpoint
(untied head) it must give the same bits; for a tied head the reference is the frozen runtime on
the twin that serializes the same values as an untied head (#38). Compared after the prompt and
after every decode: the logits of every position, every residual and the whole KV.
"""
import pytest

import tinyqwen
from inwime import ops as operators
from inwime.additive import AdditiveQwen2Runtime
from inwime.parallel import RowParallel
from inwime.qwen2_tied import qwen2_catalog
from inwime_runtime.math_cpu import NativeMath, ScalarMath
from inwime_runtime.qwen2 import Qwen2Runtime
from inwime_runtime.safetensors_source import SafetensorsSource

FX = tinyqwen.generator()
TINY = FX.TINY_TOKEN
SEQUENCE = [3, TINY, 7, 30, 5, TINY, 12, 2]
KERNEL = tinyqwen.kernel_path()
OPS_KERNEL = operators.locate({}) or next(
    (p for p in [tinyqwen.TOOLS.parent/'build'/'libinwime_ops.so'] if p.is_file()), None)
# (BF16 expansion, operators): the Python reference, and the native kernels of the Motore.
MATHS = [('python', 'python')] + ([('native', 'native')] if KERNEL and OPS_KERNEL else [])
# The Motore's native configuration since #43: the row kernel as `linear`, the operators otherwise.
ROWS = MATHS + ([('native', 'rows')] if KERNEL and OPS_KERNEL else [])


def expand(name):
    return NativeMath(str(KERNEL)) if name == 'native' else ScalarMath()


def ops(name):
    if name == 'python':
        return None
    native = operators.NativeOps(OPS_KERNEL)
    chosen = {op: native for op in operators.NAMES}
    if name == 'rows':
        chosen['linear'] = operators.NativeRows(OPS_KERNEL)
    return chosen


@pytest.fixture(scope='module')
def heads(tmp_path_factory):
    root = tmp_path_factory.mktemp('heads')
    return {head: tinyqwen.generator(head).write(root/head) for head in ('untied', 'tied', 'duplicated')}


class Trace:
    """Collects the bytes the additive runtime reports for each position."""

    def __init__(self):
        self.logits, self.residuals = {}, {}

    def residual(self, layer, position, values):
        self.residuals[layer, position] = bytes(values)

    def logit(self, position, values):
        self.logits[position] = bytes(values)


def frozen_steps(directory, chunks, tile=7):
    """Per call: logits of each position, residual of each (layer, position), whole KV."""
    steps, start = [], 0
    with Qwen2Runtime(directory, capacity=len(SEQUENCE), tile_elements=tile, read_elements=tile,
                      integrity='full') as r:
        width, vocab = r.spec.width, r.spec.vocab
        for size in chunks:
            with r.prefill(SEQUENCE[start:start+size]) as out:
                logits = bytes(out.logits)
                steps.append(dict(
                    logits={start+i: logits[i*vocab*8:(i+1)*vocab*8] for i in range(size)},
                    residuals={(layer, start+i): bytes(h)[i*width*8:(i+1)*width*8]
                               for layer, h in enumerate(out.hidden) for i in range(size)},
                    kv=tuple(bytes(v) for pair in out.kv for v in pair)))
            start += size
    return steps


def additive_steps(directory, chunks, *, block, tile=7, maths=('python', 'python'), parallel=None):
    steps, start = [], 0
    catalog = qwen2_catalog(SafetensorsSource(directory))
    with AdditiveQwen2Runtime(catalog, len(SEQUENCE), block=block, all_logits=True, integrity='full',
                              math_backend=expand(maths[0]), ops=ops(maths[1]), tile_elements=tile,
                              read_elements=tile, parallel=parallel) as r:
        vocab = r.spec.vocab
        for size in chunks:
            trace = Trace()
            with r.prefill(SEQUENCE[start:start+size], trace=trace) as out:
                last = bytes(out.logits)
                assert len(last) == vocab*8
                assert last == trace.logits[start+size-1]
                steps.append(dict(logits=trace.logits, residuals=trace.residuals,
                                  kv=tuple(bytes(v) for pair in out.kv for v in pair)))
            start += size
    return steps


# Tiles of 7 elements cut every row of every tensor; 262144 is the Motore's tile.
@pytest.mark.parametrize('maths', MATHS, ids='-'.join)
@pytest.mark.parametrize('tile', [7, 262144])
@pytest.mark.parametrize('chunks,block', [([5, 1, 1, 1], 2), ([8], 3), ([8], 8), ([3, 5], 4)])
def test_block_prefill_gives_the_bits_of_the_frozen_path(heads, chunks, block, tile, maths):
    assert (additive_steps(heads['untied'], chunks, block=block, tile=tile, maths=maths)
            == frozen_steps(heads['untied'], chunks, tile=tile))


@pytest.mark.parametrize('maths', MATHS, ids='-'.join)
@pytest.mark.parametrize('chunks,block', [([5, 1, 1, 1], 2), ([8], 3)])
def test_tied_head_gives_the_bits_of_the_frozen_path_on_the_duplicated_twin(heads, chunks, block, maths):
    assert (additive_steps(heads['tied'], chunks, block=block, maths=maths)
            == frozen_steps(heads['duplicated'], chunks))


# Row parallelism (#43): whatever the number of threads, the bits of the frozen path. min_work=0
# splits even the tiny fixture's calls, down to one row (or one head and position) per range.
# Tiles of 7 elements dispatch thousands of calls: one thread count is enough for them.
@pytest.mark.parametrize('maths', ROWS, ids='-'.join)
@pytest.mark.parametrize('tile,threads', [(262144, 1), (262144, 2), (262144, 3), (262144, 4), (262144, 8),
                                          (7, 3)])
@pytest.mark.parametrize('chunks,block', [([5, 1, 1, 1], 2), ([8], 3)])
def test_row_parallel_prefill_gives_the_bits_of_the_frozen_path(heads, chunks, block, tile, threads, maths):
    with RowParallel(threads, min_work=0, min_expand=0) as parallel:
        assert (additive_steps(heads['untied'], chunks, block=block, tile=tile, maths=maths, parallel=parallel)
                == frozen_steps(heads['untied'], chunks, tile=tile))


@pytest.mark.parametrize('maths', ROWS, ids='-'.join)
def test_row_parallel_tied_head_gives_the_bits_of_the_duplicated_twin(heads, maths):
    with RowParallel(4, min_work=0, min_expand=0) as parallel:
        assert (additive_steps(heads['tied'], [5, 1, 1, 1], block=2, tile=262144, maths=maths, parallel=parallel)
                == frozen_steps(heads['duplicated'], [5, 1, 1, 1], tile=262144))


def plan(directory, capacity, block):
    catalog = qwen2_catalog(SafetensorsSource(directory))
    return AdditiveQwen2Runtime(catalog, capacity, block=block, integrity='metadata',
                                math_backend=ScalarMath())


def test_temporary_memory_depends_on_the_block_only_and_the_kv_on_the_capacity(heads):
    c = FX.CONFIG
    width, hidden, layers, vocab = c['hidden_size'], c['intermediate_size'], c['num_hidden_layers'], c['vocab_size']
    kv_width = c['num_key_value_heads']*width//c['num_attention_heads']
    sizes = {}
    for capacity in (8, 64):
        with plan(heads['untied'], capacity, 4) as r:
            sizes[capacity] = dict(r.plan.required)
            arenas = {name: len(a) for name, a in r.control.buffers.items()}
            with r.prefill([2+i % (vocab-2) for i in range(capacity-1)]):
                pass                                   # a prompt filling the whole capacity
            with r.decode(5):
                pass
            assert {name: len(a) for name, a in r.control.buffers.items()} == arenas
    small, large = sizes[8], sizes[64]
    # Activations: 4 positions of x, norm, q, attention and delta (width) and gate, up (hidden).
    assert small['activations'] == large['activations'] == 4*(5*width+2*hidden)*8
    assert small['accumulators'] == large['accumulators'] == 4*8          # RMSNorm denominators
    assert small['output'] == large['output'] == vocab*8                  # logits of one position
    assert small['workspace'] == large['workspace'] == 0                  # nothing quadratic
    assert (small['kv'], large['kv']) == (layers*2*8*kv_width*8, layers*2*64*kv_width*8)
    assert large['metadata']-small['metadata'] == 56*8          # the token of each KV position


def test_the_block_never_exceeds_the_capacity(heads):
    with plan(heads['untied'], 3, 32) as r:
        assert r.block == 3


# -- #42: one KV bank, explicit truncation, the six rollback scenarios of ADR 0001 ---------------
#
# The reference for every scenario is a new session that prefills the final tokens from position 0
# in one call: after any truncation, divergence, cancellation or error, the next call must give
# its bits (logits of the last position and the whole published KV).

CAPACITY = 10
FIRST = [3, TINY, 7, 30, 5, TINY]              # the published state the scenarios start from
DIVERGING = [3, TINY, 7, 12, 2, 9, 4]          # shares 3 tokens with FIRST


def session(directory, maths, *, block=2, capacity=CAPACITY, **options):
    catalog = qwen2_catalog(SafetensorsSource(directory))
    options.setdefault('ops', ops(maths[1]))
    return AdditiveQwen2Runtime(catalog, capacity, block=block, integrity='metadata',
                                math_backend=expand(maths[0]), **options)


def state(out):
    return bytes(out.logits), tuple(bytes(v) for pair in out.kv for v in pair)


def fresh(directory, tokens, maths):
    with session(directory, maths) as r, r.prefill(tokens) as out:
        return state(out)


def published(r):
    """What a caller can see of the session: its published length and tokens."""
    return r.length, r.tokens


class At(Trace):
    """Runs `action` once, when the residual of the given layer and position is reported."""

    def __init__(self, layer, position, action):
        super().__init__()
        self.at, self.action = (layer, position), action

    def residual(self, layer, position, values):
        super().residual(layer, position, values)
        if (layer, position) == self.at:
            self.action()


class FailingBackend:
    """The Gestore delle regioni's file backend, whose next read fails once armed."""

    def __init__(self):
        from inwime_runtime.core import FileBackend
        self.inner, self.armed = FileBackend(), False

    def readinto(self, fd, offset, destination):
        if self.armed:
            self.armed = False
            raise OSError(5, 'injected I/O error')
        return self.inner.readinto(fd, offset, destination)


class NonfiniteOnce:
    """Operators whose next `linear` call reports a nonfinite output once armed."""

    def __init__(self, inner):
        self.inner, self.armed, self.name = inner, False, inner.name

    def __getattr__(self, op):
        call = getattr(self.inner, op)

        def checked(*args):
            if op == 'linear' and self.armed:
                self.armed = False
                return operators.NONFINITE
            return call(*args)
        return checked


@pytest.mark.parametrize('maths', MATHS, ids='-'.join)
def test_extend_to_keeps_the_common_prefix_and_computes_only_the_rest(heads, maths):
    with session(heads['untied'], maths) as r:
        with r.extend_to(FIRST):
            pass
        trace = Trace()
        with r.extend_to(FIRST+[12, 2], trace=trace) as out:      # exact extension
            assert state(out) == fresh(heads['untied'], FIRST+[12, 2], maths)
        assert {p for _, p in trace.residuals} == {6, 7}
        trace = Trace()
        with r.extend_to(DIVERGING, trace=trace) as out:         # diverging prefix
            assert state(out) == fresh(heads['untied'], DIVERGING, maths)
        assert {p for _, p in trace.residuals} == {3, 4, 5, 6}
        assert published(r) == (7, tuple(DIVERGING))
        trace = Trace()
        with r.extend_to(DIVERGING[:5], trace=trace) as out:     # a prefix of the published state
            assert state(out) == fresh(heads['untied'], DIVERGING[:5], maths)
        assert {p for _, p in trace.residuals} == {4}            # the last token gives the logits


@pytest.mark.parametrize('maths', MATHS, ids='-'.join)
def test_an_explicit_truncation_hides_the_suffix_and_the_next_extension_reuses_the_rest(heads, maths):
    with session(heads['untied'], maths) as r:
        with r.prefill(FIRST):
            pass
        version = r.version
        r.truncate(2)
        assert published(r) == (2, tuple(FIRST[:2])) and r.version == version+1
        with r.prefill([7, 12]) as out:
            assert state(out) == fresh(heads['untied'], FIRST[:2]+[7, 12], maths)
        with pytest.raises(ValueError):
            r.truncate(5)                                        # beyond the published length
        with r.decode(4):
            with pytest.raises(RuntimeError):
                r.truncate(1)                                    # a result is still open


def cancel(signal, flag_only):
    def action():
        if flag_only:
            signal.flag.value = 1        # seen only by the native operators' flag, not the runtime
        else:
            signal.set()
    return action


@pytest.mark.parametrize('maths', ROWS, ids='-'.join)
@pytest.mark.parametrize('scenario', ['cancel-event', 'cancel-operator-flag', 'io-error',
                                      'computational-error'])
@pytest.mark.parametrize('diverging', [False, True], ids=['extension', 'divergence'])
@pytest.mark.parametrize('threads', [1, 4])
def test_a_failed_extension_leaves_the_last_published_state_and_the_session_goes_on(
        heads, maths, scenario, diverging, threads):
    """Cancellation, I/O error and computational error, during an exact extension or after the
    truncation of a diverging prefix; then the session is reused (ADR 0001, six scenarios).
    The failure strikes in the second block of the call, after the first has written KV rows past
    the published length."""
    from concurrent.futures import CancelledError
    from inwime.additive import CancelSignal
    backend = FailingBackend()
    poisoned = {op: NonfiniteOnce(impl) for op, impl in ops(maths[1]).items()} if maths[1] != 'python' \
        else {op: NonfiniteOnce(operators.PythonOps()) for op in operators.NAMES}
    armed = poisoned['linear']
    with RowParallel(threads, min_work=0, min_expand=0) as parallel, \
            session(heads['untied'], maths, backend=backend, ops=poisoned, parallel=parallel) as r:
        with r.prefill(FIRST):
            pass
        target = DIVERGING if diverging else FIRST+[12, 2, 9, 4]
        common = 3 if diverging else 6
        signal = CancelSignal()
        action, error = {
            'cancel-event': (cancel(signal, False), CancelledError),
            'cancel-operator-flag': (cancel(signal, True), CancelledError),
            'io-error': (lambda: setattr(backend, 'armed', True), OSError),
            'computational-error': (lambda: setattr(armed, 'armed', True), ArithmeticError),
        }[scenario]
        with pytest.raises(error):
            r.extend_to(target, cancel_event=signal, trace=At(1, common+1, action))
        # Visible: the last published state, the truncation when the prefix diverged.
        assert published(r) == (common, tuple(target[:common]))
        signal.clear()
        trace = Trace()
        with r.extend_to(target, trace=trace) as out:
            assert state(out) == fresh(heads['untied'], target, maths)
        assert min(p for _, p in trace.residuals) == common      # the published prefix is reused


def test_a_cancel_signal_set_before_the_call_stops_it_before_any_read(heads):
    from concurrent.futures import CancelledError
    from inwime.additive import CancelSignal
    catalog = qwen2_catalog(SafetensorsSource(heads['untied']))
    with AdditiveQwen2Runtime(catalog, 4, integrity='metadata', math_backend=ScalarMath()) as r:
        signal = CancelSignal()
        signal.set()
        with pytest.raises(CancelledError):
            r.prefill([3, 4], cancel_event=signal)
        assert r.control.stats()['inference_read_bytes'] == 0 and r.length == 0
        signal.clear()
        assert signal.flag.value == 0 and not signal.is_set()


@pytest.mark.parametrize('maths', MATHS, ids='-'.join)
@pytest.mark.parametrize('head,twin', [('untied', 'untied'), ('tied', 'duplicated')])
@pytest.mark.parametrize('chunks,block', [([5, 1, 1, 1], 32), ([8], 3), ([7, 1], 2)])
def test_the_served_configuration_gives_the_frozen_last_logits_and_kv(heads, head, twin, chunks, block, maths):
    """As the Motore runs it: no trace, head and final norm on the last position of each call only."""
    frozen = frozen_steps(heads[twin], chunks, tile=262144)
    catalog = qwen2_catalog(SafetensorsSource(heads[head]))
    start = 0
    with AdditiveQwen2Runtime(catalog, len(SEQUENCE), block=block, integrity='full',
                              math_backend=expand(maths[0]), ops=ops(maths[1])) as r:
        assert r.plan.required['output'] == r.spec.vocab*8
        for size, step in zip(chunks, frozen, strict=True):
            with r.prefill(SEQUENCE[start:start+size]) as out:
                assert bytes(out.logits) == step['logits'][start+size-1]
                assert tuple(bytes(v) for pair in out.kv for v in pair) == step['kv']
            start += size


def test_kv_and_activation_growth_are_measured_separately(heads):
    """Measured with tracemalloc, not read from the plan (ADR 0001, "Memoria e isolamento").

    KV: a session of 64 positions allocates, against one of 8, exactly the KV rows (3 layers x K, V
    x 16 values x 8 bytes) and the token slot of 56 more positions. Activations: the memory a
    prefill allocates beyond the session does not grow with the prompt; 60 tokens may cost, against
    4, only their copy as arguments (far less than one activation row, 80 x 8 bytes, per position)."""
    import gc
    import tracemalloc
    tracemalloc.start()
    try:
        def built(capacity):
            gc.collect()
            before = tracemalloc.get_traced_memory()[0]
            r = plan(heads['untied'], capacity, 4)
            return r, tracemalloc.get_traced_memory()[0]-before

        built(8)[0].close()                                  # warm-up: caches, interned names
        small, small_bytes = built(8)
        large, large_bytes = built(64)
        small.close()
        assert abs((large_bytes-small_bytes) - 56*(3*2*16*8+8)) < 1024

        def prefill_growth(tokens):
            large.truncate(0)
            gc.collect()
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            with large.prefill(tokens):
                pass
            return tracemalloc.get_traced_memory()[1]-before

        prefill_growth([3, 4])                               # warm-up
        short = prefill_growth([2+i % 35 for i in range(4)])
        long = prefill_growth([2+i % 35 for i in range(60)])
        assert long-short < 56*64, (short, long)
        large.close()
    finally:
        tracemalloc.stop()
