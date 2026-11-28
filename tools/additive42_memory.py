"""Local evidence of #42 on Qwen/Qwen2.5-0.5B-Instruct (tied head), installed and verified.

Three parts, each run as its own process so that its RSS is its own:

- `plan`: the Motore loads the Checkpoint as `inwime serve` does and makes its capacity plan on
  this host; the plan, the memory probe it used and the load time are reported.
- `memory --capacity C --prompt N`: a session of capacity C built exactly as the Motore builds it,
  then a prefill of N token ids (the tokenized text of docs/VISION_AND_ROADMAP.md, repeated and
  cut). Measured separately from /proc/self/status: the RSS the session adds when it is built
  (its arenas: the KV above all, zero-filled hence resident) and the peak RSS the prefill adds on
  top (activations and transients), after the peak is reset through /proc/self/clear_refs.
  Reads: the weight bytes the Gestore delle regioni read for the prefill (`inference_read_bytes`)
  and the bytes the process read from block devices (`read_bytes` of /proc/self/io; 0 when the
  page cache serves them).
- `reuse`: on the real Checkpoint, the session is brought to a prompt A, then to a prompt B that
  diverges from A after `--common` tokens (truncation published, only the rest computed); then an
  extension of B is cancelled in its second block and the session is brought to it again. The
  last logits and the whole KV of each call are compared byte for byte with a fresh session that
  prefills the same tokens from position 0.

Nothing is downloaded; the home directory is written as '~'.

    PYTHONPATH=. INWIME_CPU_KERNEL=build/libinwime_cpu.so INWIME_OPS_KERNEL=build/libinwime_ops.so \\
        .venv-product/bin/python -m tools.additive42_memory plan --output FILE
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

from inwime import probe, registry
from inwime.additive import CancelSignal
from inwime.engine import Coordinatore

REPO_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
ROOT = Path(__file__).resolve().parents[1]


def status_kib(field):
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(field+':'):
            return int(line.split()[1])
    raise KeyError(field)


def device_read_bytes():
    for line in Path('/proc/self/io').read_text().splitlines():
        if line.startswith('read_bytes:'):
            return int(line.split()[1])
    raise KeyError('read_bytes')


def reset_peak_rss():
    Path('/proc/self/clear_refs').write_text('5')      # resets VmHWM to the current RSS


def host():
    return dict(python=platform.python_version(), machine=platform.machine(),
                kernel_release=platform.release(), cpus=os.cpu_count(),
                load_average_before=os.getloadavg(), threads='1 (single-threaded kernels)',
                temperature_and_power='NOT MEASURED')


def motore():
    model_id = '%s@%s' % (REPO_ID, REVISION)
    manifest = registry.read_json(registry.manifest_path(REPO_ID, REVISION))
    if not registry.intact(manifest):
        raise SystemExit('%s is not a verified, complete install' % model_id)
    started = time.monotonic()
    m = Coordinatore(model_id, manifest['snapshot_dir'], manifest)
    return m, dict(seconds=time.monotonic()-started, kernel=m.math.name, operators=m.operators)


def prompt_ids(m, count, offset=0):
    text = (ROOT/'docs/VISION_AND_ROADMAP.md').read_text()
    ids = []
    while len(ids) < count+offset:
        ids += m.tokenizer.encode(text)
    return ids[offset:offset+count]


def plan(args):
    memory_before = probe.memory()
    m, load = motore()
    try:
        described = m.capacity_plan.describe()
    finally:
        m.close()
    return dict(part='plan', load=load, capacity_plan=described,
                memory_probe_before_load={k: memory_before.get(k) for k in (
                    'MemTotal', 'MemAvailable', 'application_available_bytes')},
                cgroup=memory_before.get('cgroup'))


def memory(args):
    m, load = motore()
    m.close()          # only its catalog, kernel and gate are reused, on this thread
    ids = prompt_ids(m, args.prompt)
    before = status_kib('VmRSS')
    with m._session(args.capacity, 'metadata') as r:
        built = status_kib('VmRSS')
        reset_peak_rss()
        device = device_read_bytes()
        begun = time.monotonic()
        with r.prefill(ids):
            pass
        seconds = time.monotonic()-begun
        peak = status_kib('VmHWM')
        reads = dict(weight_bytes=r.stats()['inference_read_bytes'],
                     device_bytes=device_read_bytes()-device)
        required = dict(r.plan.required)
        block = r.block
    return dict(part='memory', load=load, capacity=args.capacity, prompt_tokens=len(ids), block=block,
                plan_required_bytes=required,
                rss_kib=dict(before_session=before, after_session_built=built, prefill_peak=peak),
                session_growth_bytes=(built-before)*1024, prefill_growth_bytes=(peak-built)*1024,
                prefill_seconds=seconds, prefill_reads=reads)


def state(out):
    return bytes(out.logits), b''.join(bytes(v) for pair in out.kv for v in pair)


def fresh(m, capacity, tokens):
    with m._session(capacity, 'metadata') as r, r.prefill(tokens) as out:
        return state(out)


class CancelAt:
    def __init__(self, signal, position):
        self.signal, self.position = signal, position

    def residual(self, layer, position, values):
        if position == self.position:
            self.signal.set()

    def logit(self, position, values):
        pass


def reuse(args):
    from concurrent.futures import CancelledError
    m, load = motore()
    m.close()
    a = prompt_ids(m, args.tokens)
    b = a[:args.common] + prompt_ids(m, args.tokens-args.common, offset=1000)
    extended = b + prompt_ids(m, 2*args.block, offset=2000)
    capacity = len(extended)
    checks = []
    device = device_read_bytes()
    with m._session(capacity, 'metadata') as r:
        block = r.block
        with r.extend_to(a) as out:
            checks.append(('A from an empty session', state(out) == fresh(m, capacity, a)))
        began = time.monotonic()
        with r.extend_to(b) as out:
            seconds = time.monotonic()-began
            checks.append(('B after A (divergence after %d tokens)' % args.common,
                           state(out) == fresh(m, capacity, b)))
        signal = CancelSignal()
        try:
            r.extend_to(extended, cancel_event=signal, trace=CancelAt(signal, len(b)+block))
            cancelled = False
        except CancelledError:
            cancelled = True
        visible = (r.length, r.tokens == tuple(b))
        with r.extend_to(extended) as out:
            reused = state(out)
        weight_bytes = r.stats()['inference_read_bytes']
        checks.append(('B extended after a cancelled extension', reused == fresh(m, capacity, extended)))
    return dict(part='reuse', load=load, block=block, tokens_a=len(a), tokens_b=len(b), common=args.common,
                extension_tokens=len(extended)-len(b), divergence_seconds=seconds,
                session_reads=dict(weight_bytes=weight_bytes, device_bytes_whole_part=device_read_bytes()-device),
                cancelled=cancelled, visible_after_cancel=dict(length=visible[0], tokens_are_b=visible[1]),
                checks=[dict(case=c, identical=ok) for c, ok in checks],
                prompt_sha256=hashlib.sha256(json.dumps(extended).encode()).hexdigest(),
                verdict='PASS' if cancelled and visible == (len(b), True) and all(ok for _, ok in checks)
                else 'FAIL')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = parser.add_subparsers(dest='part', required=True)
    parts.add_parser('plan')
    p = parts.add_parser('memory')
    p.add_argument('--capacity', type=int, required=True)
    p.add_argument('--prompt', type=int, required=True)
    p = parts.add_parser('reuse')
    p.add_argument('--tokens', type=int, default=96)
    p.add_argument('--common', type=int, default=60)
    p.add_argument('--block', type=int, default=32)
    for p in parts.choices.values():
        p.add_argument('--output', required=True)
    args = parser.parse_args()
    started = host()
    result = {'plan': plan, 'memory': memory, 'reuse': reuse}[args.part](args)
    result = dict(result, host=started, model='%s@%s' % (REPO_ID, REVISION))
    text = json.dumps(result, indent=2, sort_keys=True).replace(str(Path.home()), '~')
    Path(args.output).write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main()
