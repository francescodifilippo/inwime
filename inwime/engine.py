"""Motore and its single Coordinatore: the one authority over the active model and inference.

One `Coordinatore` per process. It owns the active model, its tokenizer, the verified identity
of its files and the only worker thread that computes; the HTTP layer never touches the
runtime. Under it, each request runs on a session of the Percorso additivo (`additive.py`,
#41), its own or the one of the prefix cache's slot: block prefill and the operators of
`ops.py`, bit-identical to the Percorso congelato on the certified configurations, over the
frozen Qwen2 catalog for an untied head or the additive one of `qwen2_tied` for a tied head. `INWIME_COMPUTE_PATH=frozen` rolls the Motore back to the previous
path (ADR 0001): the frozen `Qwen2Runtime` session, one position at a time, unchanged.
Its `core.Coordinator` is the Gestore delle regioni: memory reservations, leases and weight I/O
stay there. Each operator is native only if it passed the gate of `gate.py` when the model was
loaded; otherwise it is the Python reference. An imported Checkpoint is opened by the
frozen loader as is; one installed in the Hugging Face cache goes through `snapshot.py`, which
hands the same session a catalog of the verified blobs.

The frozen runtime is bound to the thread that creates it, so every runtime is created, used
and closed on the worker thread. Requests run one at a time in arrival order, behind a bounded
queue; a cancelled request stops at the next cancellation check of the runtime (before each
layer, each weight read and each operator call, and inside the native linear and attention
loops), and publishes nothing.

Tokens are chosen by `generation.Sampling` on the FP64 logits of the last position; at temperature 0 it is the
M10 greedy rule of `inwime_runtime.tokenizer.greedy` (the lowest token id wins a tie). Chat
prompts are rendered by Transformers (`chat.py`). The context capacity comes from the capacity
plan (`capacity.py`, #42), made once the model is loaded: the largest number of tokens whose session
plan, on the active Percorso computazionale, fits the application memory left, minus a reserve,
never above the Checkpoint's context or its upper limit (`--max-context`, else the certified
default). A request needing more positions gets HTTP 400 `context_length_exceeded` before it is
queued.

The prefix KV cache (#47) has a single slot: on the Percorso additivo, unless disabled, the
session is opened once at the planned capacity and kept between requests (`prefix_cache.py`).
A request reuses the published positions that match its tokens exactly, and only under the same
compatibility key: Checkpoint and its verified files, tokenizer, rendering of the prompt,
configuration, Percorso computazionale and operators, KV parameters and the Contesto autorizzato
of the request's API key. The Percorso congelato never reuses (ADR 0001, fallback).
"""
import collections
import contextlib
from concurrent.futures import CancelledError, Future
import hashlib
import os
import secrets
import threading
import time
from pathlib import Path

from inwime_runtime.core import CheckpointError, Coordinator, signature
from inwime_runtime.llama import llama_plan, read_config
from inwime_runtime.math_cpu import NativeMath, ScalarMath
from inwime_runtime.qwen2 import Qwen2Runtime
from inwime_runtime.safetensors_source import SafetensorsSource
from inwime_runtime.tokenizer import LlamaTokenizer

from . import capacity, catalog, chat, gate, kernel, probe, snapshot
from .additive import AdditiveQwen2Runtime, CancelSignal, session_plan
from .parallel import RowParallel, default_threads, valid_threads
from .prefix_cache import PrefixSlot
from .qwen2_tied import qwen2_catalog
from .generation import Sampling, TextStream


# Chat token limit when the client sets none. OpenAI's is the rest of the context; here a session
# reserves FP64 KV for prompt + limit, so a fixed limit keeps short chats cheap. The capacity plan
# bounds both anyway.
DEFAULT_CHAT_MAX_TOKENS = 512

TILE_ELEMENTS = READ_ELEMENTS = 262144     # weight tile and read size of a session on one thread
# On several threads (#43) the ranges of a 262144-element tile are too short against the cost of
# waking a thread (tens of microseconds on the certified host): a 16 MiB FP64 tile, 4 MiB staging.
PARALLEL_TILE_ELEMENTS = PARALLEL_READ_ELEMENTS = 1 << 21


def tiles(path, threads):
    """The weight tile and read size of a session: the larger ones only for the Percorso additivo
    on several threads, whose buffer budget they are."""
    if path == 'additive' and threads > 1:
        return dict(tile_elements=PARALLEL_TILE_ELEMENTS, read_elements=PARALLEL_READ_ELEMENTS)
    return dict(tile_elements=TILE_ELEMENTS, read_elements=READ_ELEMENTS)

DEFAULT_QUEUE_SIZE = 4            # requests waiting behind the one in progress

PATH_ENV = 'INWIME_COMPUTE_PATH'  # 'additive' (default) or 'frozen': the rollback of ADR 0001
PATHS = {'additive': 'percorso additivo', 'frozen': 'percorso congelato'}


class EngineError(Exception):
    """A failure with an OpenAI-style meaning: HTTP status, error type, code and parameter."""

    def __init__(self, status, message, *, type='invalid_request_error', code=None, param=None):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.param = status, message, type, code, param


def shutting_down():
    """The answer to a request the server will not complete because it is stopping: refused,
    withdrawn from the queue or cancelled in progress. A cancellation for any other reason (client
    gone, time limit) reaches no client as such."""
    return EngineError(503, 'the server is shutting down; the request was not completed',
                       type='server_error', code='shutting_down')


class NotServable(Exception):
    """The active model cannot be served by this version; the message says why."""


def math_backend():
    """The native kernel when present and bit-identical to the Python reference, else Python."""
    described = kernel.describe()
    if described['native']:
        return NativeMath(described['path'])
    return ScalarMath()


class CatalogQwen2Runtime(Qwen2Runtime):
    """`Qwen2Runtime` over a catalog given by the caller instead of one read from a directory.

    The body is `Qwen2Runtime.__init__` with its defaults (tiles of 262144 elements, synchronous
    I/O, default budget) minus the construction of the catalog: same plan, same Gestore delle
    regioni, same computation, all inherited unchanged. The catalog is the frozen one or the
    tied-head one of `qwen2_tied`; the tile sizes are parameters only so that tests can stream
    the head through partial leases."""

    def __init__(self, catalog, capacity, *, integrity, math_backend, tile_elements=262144,
                 read_elements=262144):
        self.catalog = catalog
        self.spec, self.capacity = catalog.spec, capacity
        self.plan = llama_plan(catalog, capacity, tile_elements, read_elements, 'sync')
        self.math_backend = math_backend
        self.control = Coordinator(catalog, self.plan, None, None, integrity=integrity,
                                   math_backend=math_backend)
        self._published = (0, 0, 0)
        self.running = self.failed = self.result_open = self.closed = False


class Coordinatore:
    _instance = None
    _guard = threading.Lock()

    def __init__(self, model_id, directory, manifest=None, queue_size=DEFAULT_QUEUE_SIZE, *,
                 max_context=None, reserve_bytes=capacity.DEFAULT_RESERVE_BYTES, prefix_cache=True,
                 threads=None):
        """`manifest`: the install manifest of a Checkpoint in the Hugging Face cache; None for an
        imported directory in the frozen loader's format. `queue_size`: requests that may wait
        behind the one in progress. `max_context`: upper limit of the context capacity (None: the
        certified default of the Checkpoint, else its context). `reserve_bytes`: application
        memory the capacity plan leaves to transient allocations. `prefix_cache`: False disables the
        reuse of the prefix KV between requests. `threads`: threads of the Percorso additivo's row
        parallelism (#43; None: `parallel.default_threads()`), used only if the parallel gate passes
        on this host at that count, else one thread. They never change a bit of the results; as part
        of the Percorso computazionale they are in the prefix cache's compatibility key anyway."""
        with Coordinatore._guard:
            if Coordinatore._instance is not None:
                raise RuntimeError('a Coordinatore already exists in this process')
            Coordinatore._instance = self
        self.model_id, self.directory, self.manifest = model_id, Path(directory), manifest
        self.iris = None
        self.queue_size = queue_size
        self.max_context, self.reserve_bytes = max_context, reserve_bytes
        self.prefix_cache = prefix_cache
        self.threads = default_threads() if threads is None else valid_threads(threads)
        self.catalog = self.slot = self.parallel = self.parallel_gate = None
        self._queue_lock = threading.Condition()
        self._waiting = collections.deque()
        self._running = None
        self._closing = False
        self._worker = threading.Thread(target=self._work, name='inwime-worker', daemon=True)
        self._worker.start()
        try:
            self._admit(Job(self._load)).future.result()
        except BaseException:
            self.close()
            raise

    # -- worker and queue ---------------------------------------------------------------------
    #
    # One job computes at a time, on the worker; up to `queue_size` more wait in arrival order.
    # The slot of the job in progress frees only when the worker is done with it: its runtime
    # session is closed, so nothing it reserved is still held.

    def _work(self):
        while True:
            with self._queue_lock:
                while not self._waiting and not self._closing:
                    self._queue_lock.wait()
                if not self._waiting:
                    break
                job = self._running = self._waiting.popleft()
            try:
                if job.future.set_running_or_notify_cancel():
                    try:
                        job.future.set_result(job.function(*job.args))
                    except BaseException as error:
                        job.future.set_exception(error)
            finally:
                with self._queue_lock:
                    self._running = None
                    self._queue_lock.notify_all()
        if self.slot is not None:
            self.slot.release()             # on the worker, which owns the session
        if self.parallel is not None:
            self.parallel.close()

    def _refuse(self, limit):
        """EngineError 503 when the Coordinatore is closing; with `limit`, 429 when the job in
        progress and `limit` waiting ones fill every place. Counted with the waiting ones: the
        worker may not have taken the next job yet."""
        if self._closing:
            raise shutting_down()
        if limit is not None and len(self._waiting)+(self._running is not None) > limit:
            raise EngineError(429, 'the server is busy: one inference is in progress and %d more '
                              'wait in the queue, which is full; retry later' % limit,
                              type='requests', code='queue_full')

    def check_room(self):
        """Refuse early, before a request is prepared, when the queue is already full or the
        server is stopping. Advisory: `generate` checks again when it admits the prepared request."""
        with self._queue_lock:
            self._refuse(self.queue_size)

    def waiting_count(self):
        with self._queue_lock:
            return len(self._waiting)

    def _admit(self, job, limit=None):
        """Queue `job`; with `limit`, refuse it when that many jobs already wait behind a running one."""
        with self._queue_lock:
            self._refuse(limit)
            job.coordinatore = self
            self._waiting.append(job)
            self._queue_lock.notify_all()
        return job

    def _cancel(self, job):
        with self._queue_lock:
            if job in self._waiting:
                # Never started: nothing to undo, its place frees at once.
                self._waiting.remove(job)
                job.future.cancel()
                self._queue_lock.notify_all()
                return
        job.cancel_event.set()

    def drain(self):
        """Start stopping: refuse new jobs and withdraw the waiting ones (both 503 `shutting_down`).
        The job in progress goes on; the worker stops once it is done."""
        with self._queue_lock:
            self._closing = True
            waiting, self._waiting = list(self._waiting), collections.deque()
            self._queue_lock.notify_all()
        for job in waiting:
            job.future.cancel()

    def cancel_running(self):
        """Cancel the job in progress, if any: it stops at the next cancellation check."""
        with self._queue_lock:
            running = self._running
        if running is not None:
            running.cancel_event.set()

    def close(self, timeout=60):
        """Drain, cancel the job in progress, then stop the worker once that job is unwound. The
        process stays bound to this Coordinatore while a job still runs: a second one must never
        compute next to it."""
        self.drain()
        self.cancel_running()
        self._worker.join(timeout=timeout)
        if self._worker.is_alive():
            return False
        with Coordinatore._guard:
            if Coordinatore._instance is self:
                Coordinatore._instance = None
        return True

    # -- model --------------------------------------------------------------------------------

    def _load(self):
        """Admit the active model once: adapter, tokenizer and a full SHA256 check of the weights.
        Later sessions reopen the same files and must find them unchanged."""
        try:
            config = read_config(self.directory/'config.json')
        except (OSError, ValueError) as error:
            raise NotServable('cannot read config.json: %s' % error) from error
        if config.get('model_type') != 'qwen2':
            raise NotServable('model_type %r is not served by this version: the HTTP tracer serves '
                              'Qwen2 Checkpoint, with a tied or untied head'
                              % (config.get('model_type'),))
        self.path = os.environ.get(PATH_ENV) or 'additive'
        if self.path not in PATHS:
            raise NotServable('%s=%r: expected one of %s' % (PATH_ENV, self.path, ', '.join(PATHS)))
        self.math = math_backend()
        self.ops, self.operators = gate.evaluate()
        if self.path != 'additive':
            self.threads = 1                # the Percorso congelato computes on one thread
        elif self.threads > 1:
            self.parallel_gate = gate.check_parallel(self.ops, self.math, self.threads)
            if self.parallel_gate['passed']:
                self.parallel = RowParallel(self.threads)
            else:
                self.threads = 1            # the rollback of ADR 0001: the previous path
        self.tied = config.get('tie_word_embeddings') is True
        self.reuses = bool(self.prefix_cache) and self.path == 'additive'
        try:
            if self.manifest is not None:
                self.catalog = qwen2_catalog(snapshot.snapshot_source(self.manifest))
            with self._session(1, 'full') as runtime:
                self.verified = dict(runtime.control.stamps)
                adapter = runtime.catalog
                stats = runtime.control.stats()
                self.integrity_read_bytes = stats['integrity_read_bytes']
                self.integrity_read_ns = stats['integrity_read_ns']
        except (OSError, ValueError, KeyError) as error:
            # CheckpointError is a ValueError: unsupported config, missing descriptor, checksum mismatch.
            raise NotServable('%s: %s' % (type(error).__name__, error)) from error
        try:
            self.tokenizer = LlamaTokenizer(self.directory)
        except Exception as error:      # the tokenizers library raises a bare Exception
            raise NotServable('tokenizer: %s: %s' % (type(error).__name__, error)) from error
        self.chat, self.chat_unavailable = chat.load(self.directory)
        try:
            self.generation_config = read_config(self.directory/'generation_config.json')
        except (OSError, ValueError):
            self.generation_config = {}
        if not isinstance(self.generation_config, dict):
            self.generation_config = {}
        # Planned last, once everything the process keeps for the model is resident.
        try:
            self.capacity_plan = capacity.plan(
                lambda tokens: self._plan(adapter, tokens), context=adapter.spec.context,
                upper_limit=self.max_context if self.max_context is not None
                else capacity.certified_upper_limit(*self._identity()), memory=probe.memory(),
                reserve_bytes=self.reserve_bytes, prefix_slot=self.reuses)
        except capacity.CapacityError as error:
            raise NotServable('capacity plan: %s' % error) from error
        self.context = self.capacity_plan.capacity
        if self.reuses:
            self.compatibility = self._compatibility(adapter)
            self.slot = PrefixSlot(lambda: self._session(self.context, 'metadata'))

    def _identity(self):
        """(repository, Revisione) of an installed Checkpoint; (None, None) for an imported one."""
        if self.manifest is None:
            return None, None
        return self.manifest.get('repo_id'), self.manifest.get('revision')

    def _compatibility(self, adapter):
        """What the KV of a token sequence depends on, besides the tokens and the Contesto
        autorizzato: a slot filled under another value is never reused."""
        def digest(*names):
            h = hashlib.sha256()
            for name in names:
                path = self.directory/name
                h.update(name.encode()+b'\0')
                h.update(path.read_bytes() if path.is_file() else b'(absent)')
                h.update(b'\0')
            return h.hexdigest()
        return (('checkpoint', self.model_id, self._identity(), tuple(sorted(
                    (name, size, expected) for name, (size, expected) in adapter.files.items())),
                 tuple(sorted(self.verified.items()))),
                ('tokenizer', digest('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
                                     'special_tokens_map.json', 'added_tokens.json')),
                ('configuration', digest('config.json'), adapter.spec),
                ('path', self.path, self.math.name, tuple(sorted((n, o.name) for n, o in self.ops.items())),
                 self.threads, tuple(sorted(tiles(self.path, self.threads).items()))),
                ('kv', self._plan(adapter, self.context).arrays['kv']))     # arena, element count, type

    def _unchanged(self, runtime):
        """The open files of a session are still those verified at start-up, and so are their paths."""
        for name, fd in runtime.control.fds.items():
            try:
                now = os.stat(runtime.catalog.directory/name, follow_symlinks=False)
            except OSError:
                return False
            path = (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns)
            if not signature(fd) == path == self.verified.get(name):
                return False
        return set(runtime.control.fds) == set(self.verified)

    def _plan(self, adapter, tokens):
        """The memory plan of a session of `tokens` positions on the active Percorso computazionale."""
        sizes = tiles(self.path, self.threads)
        if self.path == 'frozen':
            return llama_plan(adapter, tokens, sizes['tile_elements'], sizes['read_elements'], 'sync')
        return session_plan(adapter, tokens, **sizes)

    def _session(self, positions, integrity):
        # An imported directory is read again for each session, as `Qwen2Runtime` does.
        adapter = (self.catalog if self.catalog is not None
                   else qwen2_catalog(SafetensorsSource(self.directory)))
        sizes = tiles(self.path, self.threads)
        if self.path == 'frozen':
            return CatalogQwen2Runtime(adapter, positions, integrity=integrity, math_backend=self.math,
                                       **sizes)
        return AdditiveQwen2Runtime(adapter, positions, integrity=integrity, math_backend=self.math,
                                    ops=self.ops, parallel=self.parallel, **sizes)

    # -- requests -----------------------------------------------------------------------------
    #
    # A request is prepared off the worker (tokenization and chat rendering only read the
    # tokenizers), so a refused request gets its HTTP error at once, even behind a long inference.

    def _check_context(self, prompt_tokens, max_tokens, param):
        if prompt_tokens+max_tokens > self.context:
            raise EngineError(400, "this model's maximum context length is %d tokens; the request has %d "
                              'prompt tokens and max_tokens %d' % (self.context, prompt_tokens, max_tokens),
                              code='context_length_exceeded', param=param)

    def _sampling(self, client):
        return Sampling(client, self.generation_config, secrets.randbits(63))

    def prepare_completion(self, prompt, max_tokens, client, context=None):
        """`client`: the sampling parameters the request sets (generation.client_parameters).
        `context`: the Contesto autorizzato of the request; None never uses the prefix cache."""
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise EngineError(400, 'the prompt has no tokens', param='prompt')
        self._check_context(len(ids), max_tokens, 'prompt')
        return Prepared(ids, max_tokens, self.tokenizer.decode, self._sampling(client), context,
                        'tokenizer')

    def prepare_chat(self, messages, tools, max_tokens, client, context=None):
        """`max_tokens` None: DEFAULT_CHAT_MAX_TOKENS, or the rest of the context if smaller."""
        if self.chat is None:
            raise EngineError(400, 'the active model %s cannot chat: %s; /v1/completions remains available'
                              % (self.model_id, self.chat_unavailable), code='chat_template_unavailable',
                              param='messages')
        try:
            _, ids = self.chat.render(messages, tools)
        except Exception as error:      # jinja2 errors, or the template's own raise_exception()
            raise EngineError(400, 'the chat template rejected the messages: %s'
                              % catalog.printable(str(error))[:500], code='chat_template_error',
                              param='messages') from error
        if max_tokens is None:
            max_tokens = max(1, min(DEFAULT_CHAT_MAX_TOKENS, self.context-len(ids)))
        self._check_context(len(ids), max_tokens, 'messages')
        return Prepared(ids, max_tokens, self.chat.decode, self._sampling(client), context,
                        ('chat template', hashlib.sha256(
                            str(self.chat.tokenizer.chat_template).encode()).hexdigest()))

    def generate(self, prepared, emit=None):
        """Queue a prepared request for the worker; returns its `Job`, whose `future` gives the
        result. `emit(text)` is called on the worker with each piece of text as it becomes final.
        Raises EngineError 429 when the queue is full."""
        job = Job(self._generate, prepared, emit)
        job.args += (job.cancel_event, time.monotonic_ns() if self.iris else None)
        return self._admit(job, self.queue_size)

    def _generate(self, prepared, emit, cancel_event, queued=None):
        """Prefill the prompt ids, then choose and decode tokens until `max_tokens` tokens, an EOS
        token (counted, without text) or a stop sequence (its token counted, its text dropped).

        `cancel_event` goes to every runtime call, which checks it before each layer and each weight
        read and rolls back its candidate KV when it raises: a cancelled request publishes nothing
        and its session is closed, or back in the prefix slot with its last published state, before
        the worker takes the next job."""
        try:
            if queued is not None:
                with self.iris.observe(queued, len(prepared.ids)):
                    return self._compute(prepared, emit, cancel_event)
            return self._compute(prepared, emit, cancel_event)
        except CancelledError as error:
            raise shutting_down() from error

    def _compute(self, prepared, emit, cancel_event):
        if cancel_event.is_set():
            raise CancelledError('cancelled before it started')
        ids, max_tokens, sampling = prepared.ids, prepared.max_tokens, prepared.sampling
        changed = EngineError(500, 'the Checkpoint files changed after their verification at start-up; '
                              'restart the server to verify them again', type='server_error',
                              code='checkpoint_changed')
        reuse = self.slot is not None and prepared.context is not None
        if self.slot is not None and not reuse:
            # A request without a Contesto autorizzato never reuses; its own session must not sit
            # beside the slot's, which the capacity plan does not allow.
            self.slot.release()
        try:
            if reuse:
                runtime, owned = self.slot.acquire(), contextlib.nullcontext()
            else:
                runtime = owned = self._session(len(ids)+max_tokens-1, 'metadata')
        except CheckpointError as error:
            # Admitted at start-up, so any rejection now means its files changed since then.
            raise changed from error
        text = TextStream(prepared.decode, sampling.stop)
        emit = emit or (lambda delta: None)
        generated = []
        with owned, (self.iris.weights(runtime.control) if self.iris else contextlib.nullcontext()):
            if not self._unchanged(runtime):
                # Same device, inode, size and times as the files hashed at start-up, or no inference.
                if reuse:
                    self.slot.release()
                raise changed
            vocab = runtime.spec.vocab
            if reuse:
                key = (self.compatibility, prepared.rendering, prepared.context)
                first = self.slot.extend_to(key, ids, cancel_event=cancel_event)
            else:
                first = runtime.prefill(ids, cancel_event=cancel_event)
            reused = self.slot.reused if reuse else 0
            with first as result:
                # The last position's logits: the only ones of the additive path, the last row of the frozen one.
                logits = result.logits
                chosen = sampling.choose(logits[len(logits)-vocab:], ids)
            while True:
                generated.append(chosen)
                if self.iris:
                    self.iris.token(reused)
                if chosen in self.tokenizer.eos:
                    break
                delta = text.push(chosen)
                if delta:
                    emit(delta)
                if text.stopped or len(generated) == max_tokens:
                    break
                with runtime.decode(chosen, cancel_event=cancel_event) as result:
                    chosen = sampling.choose(result.logits[:vocab], ids+generated)
        delta = text.finish()
        if delta:
            emit(delta)
        stopped = text.stopped or generated[-1] in self.tokenizer.eos
        return {'text': text.released, 'finish_reason': 'stop' if stopped else 'length',
                'prompt_tokens': len(ids), 'completion_tokens': len(generated),
                'diagnostics': {'prompt_token_ids': ids, 'completion_token_ids': generated,
                                'sampling': sampling.describe(),
                                'computation': self._computation(runtime),
                                'prefix_cache': {'enabled': reuse, 'reused_tokens': reused}}}

    def _computation(self, runtime):
        out = {'path': PATHS[self.path], 'kernel': self.math.name, 'threads': self.threads,
               'adapter': 'TiedQwen2Catalog (additive, tied head)' if self.tied else 'Qwen2Catalog (frozen)'}
        if self.path == 'additive':
            out.update(block_positions=runtime.block,
                       operators={name: impl.name for name, impl in self.ops.items()})
        return out


class Job:
    """One unit of work for the worker: queued, then computed, cancellable at any point."""

    def __init__(self, function, *args):
        self.function, self.args = function, args
        self.future = Future()
        self.cancel_event = CancelSignal()      # also seen inside the native operators
        self.coordinatore = None

    def result(self):
        """The result of a done job; EngineError 503 `shutting_down` if it was withdrawn from the
        queue before it started."""
        if self.future.cancelled():
            raise shutting_down()
        return self.future.result()

    def cancel(self):
        """Withdraw the job: a waiting one leaves the queue at once; a running one gets its
        cancellation event, checked by the runtime, and keeps its slot until the worker has
        unwound it. Harmless once the job is done."""
        if self.coordinatore is not None:
            self.coordinatore._cancel(self)


class Prepared:
    """A request ready for the worker: prompt ids, token limit, decoder of its text, sampling."""

    def __init__(self, ids, max_tokens, decode, sampling, context=None, rendering=None):
        """`context`: the Contesto autorizzato; `rendering`: how the prompt became its ids."""
        self.ids, self.max_tokens, self.decode, self.sampling = ids, max_tokens, decode, sampling
        self.context, self.rendering = context, rendering
