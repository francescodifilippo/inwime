"""Local evidence of #43 on Qwen/Qwen2.5-0.5B-Instruct: prefill and decode with row parallelism.

One configuration per process, so that each peak RSS is its own: a prompt of `--tokens` token
ids (docs/VISION_AND_ROADMAP.md tokenized, repeated and cut, as in #41), prefilled through a
session built as the Motore builds it (Percorso additivo, the gate's operators, the Motore's
tiles) with a `RowParallel` of `--threads`, then `--decode` greedy decode steps. Reported:

- wall times of the prefill and of each decode step, tokens per second;
- SHA256 of the logits of every call and of the published KV: equal digests across thread
  counts are the bit-identity of the real Checkpoint (compared by `summary`);
- logical weight bytes the Gestore delle regioni read, and the bytes the process really fetched
  from storage (`read_bytes` of /proc/self/io: zero when every page came from the page cache);
- peak RSS, the memory plan;
- host state before, right after the prefill and at the end: load average, AC/battery, power
  scheme and processor performance (% of nominal, % of maximum frequency: a throttling CPU shows
  here) of the Windows host (PowerShell), CPU temperature when readable (on this host it is not:
  NOT MEASURED). Each run first waits for a 1-minute load average below 1.5.

`--cache cold` evicts the Checkpoint files from the Linux page cache after the Motore's start-up
check (posix_fadvise DONTNEED: no root, nothing written) right before the prefill and before each
decode step, so every call reads its weights from storage; the WSL2
VHDX may still be cached by the Windows host, which this cannot control. `--cache warm` keeps
the pages the start-up check has just read (the whole Checkpoint, when it fits the page cache).

    PYTHONPATH=. INWIME_CPU_KERNEL=build/libinwime_cpu.so INWIME_OPS_KERNEL=build/libinwime_ops.so \\
        .venv-product/bin/python -m tools.rows43_bench run --threads 8 --cache warm --output FILE
    .venv-product/bin/python -m tools.rows43_bench summary FILE...
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time

from inwime import gate, registry
from inwime.additive import AdditiveQwen2Runtime
from inwime.engine import Coordinatore, tiles
from inwime.parallel import RowParallel

REPO_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
POWER_SCRIPT = (
    "$b=Get-CimInstance Win32_Battery; 'AC|{0}|{1}' -f $b.BatteryStatus, $b.EstimatedChargeRemaining;"
    "'SCHEME|' + (powercfg /getactivescheme);"
    "try { Get-CimInstance -Namespace root/wmi MSAcpi_ThermalZoneTemperature -ErrorAction Stop |"
    " % { 'T|{0}|{1}' -f $_.InstanceName, (($_.CurrentTemperature/10)-273.15) } }"
    " catch { 'T|NOT MEASURED|' + $_.Exception.Message };"
    "Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -Filter \"Name='_Total'\" |"
    " % { 'PERF|{0}|{1}' -f $_.PercentProcessorPerformance, $_.PercentofMaximumFrequency }")
BATTERY_STATUS = {1: 'discharging (battery)', 2: 'AC connected'}


def power_state():
    """The Windows host's power source, scheme and thermal zones, as far as readable; else None."""
    try:
        done = subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', POWER_SCRIPT],
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    out = dict(temperatures=[])
    for line in done.stdout.decode('utf-8', 'replace').splitlines():
        kind, _, rest = line.strip().partition('|')
        if kind == 'AC':
            status, _, charge = rest.partition('|')
            out['battery_status'] = BATTERY_STATUS.get(int(status) if status.isdigit() else None, status or 'unknown')
            out['battery_percent'] = int(charge) if charge.isdigit() else None
        elif kind == 'SCHEME':
            out['power_scheme'] = rest.strip()
        elif kind == 'T':
            out['temperatures'].append(rest)
        elif kind == 'PERF':
            performance, _, maximum = rest.partition('|')
            out['percent_processor_performance'] = int(performance) if performance.isdigit() else None
            out['percent_of_maximum_frequency'] = int(maximum) if maximum.isdigit() else None
    return out


def cool_down(limit=1.5, timeout=900):
    """Wait, at most `timeout` seconds, until the 1-minute load average is below `limit`."""
    began = time.monotonic()
    while os.getloadavg()[0] >= limit and time.monotonic()-began < timeout:
        time.sleep(5)
    return dict(limit=limit, waited_seconds=round(time.monotonic()-began, 1), load_average=os.getloadavg())


def host_state():
    return dict(load_average=os.getloadavg(), power=power_state())


def storage_read_bytes():
    for line in Path('/proc/self/io').read_text().splitlines():
        if line.startswith('read_bytes:'):
            return int(line.split()[1])
    return None


def evict(directory):
    """Drop the Checkpoint's pages from the Linux page cache (clean pages only; no root)."""
    evicted = 0
    for path in sorted(Path(directory).glob('*.safetensors')):
        fd = os.open(path.resolve(), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            evicted += os.fstat(fd).st_size
        finally:
            os.close(fd)
    return evicted


def prompt_ids(tokenizer, tokens):
    text, ids = (ROOT/'docs/VISION_AND_ROADMAP.md').read_text(), []
    while len(ids) < tokens:
        ids += tokenizer.encode(text)
    return ids[:tokens]


def digest(*buffers):
    h = hashlib.sha256()
    for b in buffers:
        h.update(bytes(b))
    return h.hexdigest()


def run(args):
    cooled = cool_down()
    before = host_state()
    model_id = '%s@%s' % (REPO_ID, REVISION)
    manifest = registry.read_json(registry.manifest_path(REPO_ID, REVISION))
    if not registry.intact(manifest):
        raise SystemExit('%s is not a verified, complete install' % model_id)
    m = Coordinatore(model_id, manifest['snapshot_dir'], manifest, threads=1)
    m.close()          # its catalog, kernel, operators and tokenizer are reused on this thread
    ids = prompt_ids(m.tokenizer, args.tokens)
    capacity = len(ids)+args.decode
    sizes = tiles('additive', args.threads)
    # As the Motore: the parallel gate first, and no RowParallel on one thread.
    parallel_gate = gate.check_parallel(m.ops, m.math, args.threads) if args.threads > 1 else None
    if parallel_gate is not None and not parallel_gate['passed']:
        raise SystemExit('parallel gate failed: %s' % parallel_gate['detail'])
    parallel = RowParallel(args.threads) if args.threads > 1 else None
    calls, evicted = [], 0
    try:
        with AdditiveQwen2Runtime(m.catalog, capacity, integrity='metadata', math_backend=m.math,
                                  ops=m.ops, parallel=parallel, **sizes) as r:
            vocab, token = r.spec.vocab, None
            for step in range(1+args.decode):
                if args.cache == 'cold':     # before every call: decode steps read from storage too
                    evicted += evict(manifest['snapshot_dir'])
                read_before, logical_before = storage_read_bytes(), r.stats()['inference_read_bytes']
                began = time.monotonic()
                with (r.prefill(ids) if step == 0 else r.decode(token)) as out:
                    seconds = time.monotonic()-began
                    logits = out.logits
                    token = max(range(vocab), key=logits.__getitem__)      # greedy, lowest id on ties
                    calls.append(dict(kind='prefill' if step == 0 else 'decode', seconds=seconds, token=token,
                                      logits_sha256=digest(logits),
                                      storage_read_bytes=storage_read_bytes()-read_before,
                                      logical_read_bytes=r.stats()['inference_read_bytes']-logical_before))
                    if step == args.decode:          # the published KV after the last call
                        kv_sha256 = digest(*(v for pair in out.kv for v in pair))
                if step == 0:
                    after_prefill = host_state()     # the host right after the long load
            stats = r.stats()
            plan = dict(r.plan.required)
    finally:
        if parallel is not None:
            parallel.close()
    prefill, decodes = calls[0], calls[1:]
    return dict(
        part='run', model=model_id, threads=args.threads, cache=args.cache, prompt_tokens=len(ids),
        prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        operators=stats['operators'], kernel=stats['math_backend'], block=stats['block_positions'],
        tile_elements=sizes['tile_elements'], read_elements=sizes['read_elements'], parallel_gate=parallel_gate,
        min_work=parallel and parallel.min_work, min_expand=parallel and parallel.min_expand,
        prefill_seconds=prefill['seconds'], prefill_tokens_per_second=len(ids)/prefill['seconds'],
        decode_seconds=[c['seconds'] for c in decodes],
        decode_tokens_per_second=len(decodes)/sum(c['seconds'] for c in decodes) if decodes else None,
        greedy_tokens=[c['token'] for c in calls], logits_sha256=[c['logits_sha256'] for c in calls],
        kv_sha256=kv_sha256, evicted_bytes=evicted,
        prefill_logical_read_bytes=prefill['logical_read_bytes'],
        prefill_storage_read_bytes=prefill['storage_read_bytes'],
        decode_logical_read_bytes=[c['logical_read_bytes'] for c in decodes],
        decode_storage_read_bytes=[c['storage_read_bytes'] for c in decodes],
        bf16_expand_ns=stats['bf16_expand_ns'], plan_bytes=plan, plan_total=sum(plan.values()),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        host=dict(python=platform.python_version(), kernel_release=platform.release(), cpus=os.cpu_count(),
                  affinity=len(os.sched_getaffinity(0)), cool_down=cooled, before=before,
                  after_prefill=after_prefill, after=host_state()))


def summary(paths):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    groups = {}
    for r in runs:
        groups.setdefault((r['prompt_tokens'], len(r['decode_seconds'])), []).append(r)
    out = []
    for (tokens, _), group in sorted(groups.items()):
        reference = next((r for r in group if r['threads'] == 1), None)   # bits of one thread
        for r in sorted(group, key=lambda r: (r['cache'], r['threads'])):
            out.append(dict(
                prompt_tokens=tokens, threads=r['threads'], cache=r['cache'],
                prefill_seconds=round(r['prefill_seconds'], 2),
                prefill_tokens_per_second=round(r['prefill_tokens_per_second'], 2),
                decode_tokens_per_second=r['decode_tokens_per_second'] and round(r['decode_tokens_per_second'], 2),
                storage_read_bytes=r['prefill_storage_read_bytes'], peak_rss_bytes=r['peak_rss_bytes'],
                bits_equal_to_one_thread=None if reference is None else (
                    r['logits_sha256'] == reference['logits_sha256'] and r['kv_sha256'] == reference['kv_sha256'])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='part', required=True)
    r = sub.add_parser('run')
    r.add_argument('--threads', type=int, required=True)
    r.add_argument('--cache', choices=('warm', 'cold'), required=True)
    r.add_argument('--tokens', type=int, default=5317)
    r.add_argument('--decode', type=int, default=8)
    r.add_argument('--output', type=Path, required=True)
    s = sub.add_parser('summary')
    s.add_argument('files', nargs='+')
    args = p.parse_args()
    if args.part == 'summary':
        print(json.dumps(summary(args.files), indent=1))
        return
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('threads', 'cache', 'prompt_tokens', 'prefill_seconds',
                                            'decode_tokens_per_second', 'prefill_storage_read_bytes',
                                            'peak_rss_bytes')}))


if __name__ == '__main__':
    main()
