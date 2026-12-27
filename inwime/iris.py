"""Iris: passive, bounded telemetry for one Coordinatore. No prompt or model identifiers."""
from collections import deque
from concurrent.futures import CancelledError
from contextlib import contextmanager
import hmac
from importlib.resources import files
from pathlib import Path
import secrets
import threading
import time

from starlette.responses import JSONResponse, Response
from starlette.routing import Route


def _fields(name):
    try:
        return {key: int(value.split()[0])
                for line in Path('/proc/self', name).read_text().splitlines()
                for key, _, value in [line.partition(':')]
                if key in ('VmRSS', 'VmHWM', 'read_bytes')}
    except (OSError, ValueError, IndexError):
        return {}


def _rate(value, previous, seconds):
    if value is not None and previous is not None and value >= previous and seconds > 0:
        return (value-previous)/seconds
    return None


def _counters(control):
    # Called only by the owning worker, at request boundaries. No deep scan of buffers.
    stats = control.timeline.stats()
    return dict(logical_bytes=control.logical_requested_bytes, weight_bytes=control.inference_bytes,
                read_ns=stats['read_union_ns'], compute_ns=stats['compute_ns'],
                overlap_ns=stats['overlap_ns'], expand_ns=control.expand_ns, wait_ns=stats['data_wait_ns'])


class Iris:
    def __init__(self):
        self.viewer = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.samples = deque(maxlen=120)
        self.recent = deque(maxlen=32)
        self.totals = dict(ok=0, cancelled=0, failed=0, tokens=0, missed=0)
        self.active = self.previous = None
        self.origin = time.monotonic()
        self.thread = None

    def start(self, engine):
        plan = engine.capacity_plan
        self.config = dict(context=engine.context, threads=engine.threads, path=engine.path,
                           kv_plan_bytes=plan.required['kv'], session_plan_bytes=plan.total_bytes,
                           queue_limit=engine.queue_size, integrity_bytes=engine.integrity_read_bytes)
        self._sample(engine)
        self.thread = threading.Thread(target=self._collect, args=(engine,), daemon=True, name='iris')
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)

    def _collect(self, engine):
        while not self.stop.wait(1):
            self._sample(engine)

    def _sample(self, engine):
        try:
            status = _fields('status')
            storage = _fields('io').get('read_bytes')
            now, cpu, queue = time.monotonic(), time.process_time(), engine.waiting_count()
            with self.lock:
                tokens = self.totals['tokens']
                prev = self.previous or (now, cpu, storage, tokens)
                dt = now-prev[0]
                self.samples.append(dict(t=round(now-self.origin, 3), queue=queue,
                    cpu_cores=_rate(cpu, prev[1], dt), storage_Bps=_rate(storage, prev[2], dt),
                    tokens_s=_rate(tokens, prev[3], dt), storage_bytes=storage,
                    rss_kib=status.get('VmRSS'), peak_kib=status.get('VmHWM')))
                self.previous = now, cpu, storage, tokens
        except Exception:
            self.missed()

    def missed(self):
        with self.lock:
            self.totals['missed'] += 1

    def snapshot(self):
        with self.lock:
            return dict(schema='inwime-iris/1', config=self.config, totals=self.totals.copy(),
                        active=self.active.copy() if self.active else None,
                        samples=list(self.samples), recent=list(self.recent))

    @contextmanager
    def observe(self, queued, prompt):
        start = time.monotonic_ns()
        with self.lock:
            self.active = dict(prompt=prompt, tokens=0, queue_ns=start-queued,
                               first_ns=None, decode_tps=None, reused=None)
        self.start_ns, self.baseline = start, None
        outcome = 'failed'
        try:
            yield
            outcome = 'ok'
        except CancelledError:
            outcome = 'cancelled'
            raise
        finally:
            end = time.monotonic_ns()
            with self.lock:
                self.totals[outcome] += 1
                self.recent.appendleft(dict(self.active, duration_ns=end-start, outcome=outcome))
                self.active = None

    @contextmanager
    def weights(self, control):
        try:
            self.baseline = _counters(control)
        except Exception:
            self.missed()
        try:
            yield
        finally:
            try:
                if self.baseline is not None:
                    delta = {k: v-self.baseline[k] for k, v in _counters(control).items()}
                    with self.lock:
                        self.active.update(delta)
            except Exception:
                self.missed()

    def token(self, reused):
        elapsed = time.monotonic_ns()-self.start_ns
        with self.lock:
            row = self.active
            self.totals['tokens'] += 1
            row['tokens'] += 1
            if row['first_ns'] is None:
                row.update(first_ns=elapsed, reused=reused)
            elif elapsed > row['first_ns']:
                row['decode_tps'] = (row['tokens']-1)*1e9/(elapsed-row['first_ns'])

    def routes(self):
        # The static shell contains no data. A separate read-only capability, never an API key,
        # is required even on loopback. Do not allow cross-origin framing or third-party assets.
        headers = {'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
                   'X-Content-Type-Options': 'nosniff', 'Cross-Origin-Resource-Policy': 'same-origin',
                   'Content-Security-Policy': "default-src 'none'; script-src 'unsafe-inline'; "
                   "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"}
        html = files('inwime').joinpath('iris.html').read_bytes()

        async def panel(request):
            return Response(html, media_type='text/html', headers=headers)

        async def metrics(request):
            auth = request.headers.get('authorization', '').encode('latin-1')
            if not hmac.compare_digest(auth, ('Bearer '+self.viewer).encode()):
                return Response(status_code=401, headers=headers)
            return JSONResponse(self.snapshot(), headers=headers)

        return [Route('/iris', panel), Route('/iris/data', metrics)]
