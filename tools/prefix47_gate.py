"""Local evidence of #47 on Qwen/Qwen2.5-0.5B-Instruct (tied head), installed and verified.

Two parts, each run as its own process so that its RSS is its own:

- `slot`: the Motore loads the Checkpoint as `inwime serve` does; a `PrefixSlot` over sessions
  built exactly as the Motore builds them (capacity `--capacity`) takes a sequence of requests:
  a first turn, its next turn (an exact extension), a divergent turn, the same tokens under
  another Contesto autorizzato (no reuse, eviction), then the first key again. The last logits
  and the whole KV of every call are compared byte for byte with a fresh session that prefills
  the same tokens from position 0; the positions reused and the time of each call are reported.
  RSS: what the slot retains once its session is built, against the plan's figure.
- `turns`: the Motore serves a chat of three turns rendered by the Checkpoint's chat template,
  through `prepare_chat` and `generate` as the HTTP layer calls them, greedy with
  repetition_penalty 1, under one Contesto autorizzato; then the same turns with the prefix
  cache disabled. Reported: the token ids of both runs (token parity), the positions reused and
  the seconds of each turn; for each run, the bytes the process read from block devices
  (start-up SHA256 check included; 0 when the page cache serves them).

Nothing is downloaded; the home directory is written as '~'.

    PYTHONPATH=. INWIME_CPU_KERNEL=build/libinwime_cpu.so INWIME_OPS_KERNEL=build/libinwime_ops.so \\
        .venv-product/bin/python -m tools.prefix47_gate slot --output FILE
"""
import argparse
import json
from pathlib import Path
import time

from inwime import registry
from inwime.additive import session_block
from inwime.engine import Coordinatore
from inwime.prefix_cache import PrefixSlot
from tools.additive42_memory import (REPO_ID, REVISION, device_read_bytes, host, prompt_ids, state,
                                     status_kib)


def motore(prefix_cache=True):
    model_id = '%s@%s' % (REPO_ID, REVISION)
    manifest = registry.read_json(registry.manifest_path(REPO_ID, REVISION))
    if not registry.intact(manifest):
        raise SystemExit('%s is not a verified, complete install' % model_id)
    started = time.monotonic()
    m = Coordinatore(model_id, manifest['snapshot_dir'], manifest, prefix_cache=prefix_cache)
    return m, dict(seconds=time.monotonic()-started, kernel=m.math.name, operators=m.operators)


def slot(args):
    m, load = motore()
    m.close()          # only its catalog, kernel and gate are reused, on this thread
    first = prompt_ids(m, args.tokens)
    following = first + prompt_ids(m, args.step, offset=1000)
    divergent = first[:args.common] + prompt_ids(m, args.step, offset=2000)
    requests = [('first turn, empty slot', 'A', first, 0),
                ('next turn, exact extension', 'A', following, len(first)),
                ('divergent turn', 'A', divergent, args.common),
                ('same tokens, another Contesto autorizzato', 'B', divergent, 0),
                ('first key again, after the eviction', 'A', divergent, 0),
                ('first key, same tokens again', 'A', divergent, len(divergent)-1)]
    capacity = args.capacity
    before = status_kib('VmRSS')
    s = PrefixSlot(lambda: m._session(capacity, 'metadata'))
    calls = []
    device = device_read_bytes()
    try:
        s.acquire()
        built = status_kib('VmRSS')
        for case, key, tokens, expected in requests:
            began = time.monotonic()
            with s.extend_to(('compatibility', key), tokens) as out:
                seconds = time.monotonic()-began
                got = state(out)
            with m._session(len(tokens), 'metadata') as r, r.prefill(tokens) as out:
                identical = got == state(out)
            calls.append(dict(case=case, context=key, tokens=len(tokens), reused=s.reused,
                              expected_reused=expected, seconds=seconds, identical=identical))
        retained = s.retained_bytes
        weight_bytes = s.session.stats()['inference_read_bytes']
    finally:
        s.release()
    return dict(part='slot', load=load, capacity=capacity, block=session_block(capacity),
                slot_retained_plan_bytes=retained, slot_rss_growth_bytes=(built-before)*1024,
                calls=calls, slot_weight_read_bytes=weight_bytes,
                device_bytes_whole_part=device_read_bytes()-device,
                verdict='PASS' if all(c['identical'] and c['reused'] == c['expected_reused'] for c in calls)
                else 'FAIL')


CONVERSATION = [
    'Spiega in due frasi che cosa fa un Coordinatore in un motore di inferenza.',
    'E in una frase sola, perché serve un solo slot per la cache del prefisso?',
    'Riassumi la conversazione in cinque parole.',
]


def chat_turns(m, max_tokens):
    from inwime.generation import client_parameters
    messages, turns = [{'role': 'system', 'content': 'Rispondi in italiano, in modo conciso.'}], []
    client = client_parameters({'temperature': 0, 'repetition_penalty': 1})
    for question in CONVERSATION:
        messages.append({'role': 'user', 'content': question})
        prepared = m.prepare_chat(messages, None, max_tokens, client, context='sha256:evidence')
        began = time.monotonic()
        result = m.generate(prepared).result()
        seconds = time.monotonic()-began
        d = result['diagnostics']
        turns.append(dict(prompt_tokens=len(d['prompt_token_ids']), completion_token_ids=d['completion_token_ids'],
                          prefix_cache=d['prefix_cache'], seconds=seconds))
        messages.append({'role': 'assistant', 'content': result['text']})
    return turns


def turns(args):
    runs = {}
    for name, enabled in (('prefix_cache', True), ('no_prefix_cache', False)):
        device = device_read_bytes()
        m, load = motore(enabled)
        try:
            runs[name] = dict(load=load, capacity=m.context, slot_bytes=m.capacity_plan.slot_bytes,
                              integrity_read_bytes=m.integrity_read_bytes,
                              turns=chat_turns(m, args.max_tokens))
        finally:
            m.close()
        runs[name]['device_read_bytes'] = device_read_bytes()-device
    cached, plain = runs['prefix_cache']['turns'], runs['no_prefix_cache']['turns']
    parity = [a['completion_token_ids'] == b['completion_token_ids'] for a, b in zip(cached, plain)]
    reused = [t['prefix_cache']['reused_tokens'] for t in cached]
    return dict(part='turns', max_tokens=args.max_tokens, runs=runs, token_parity=parity,
                verdict='PASS' if all(parity) and reused[0] == 0 and all(r > 0 for r in reused[1:])
                and all(t['prefix_cache']['reused_tokens'] == 0 for t in plain) else 'FAIL')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = parser.add_subparsers(dest='part', required=True)
    p = parts.add_parser('slot')
    p.add_argument('--capacity', type=int, default=512)
    p.add_argument('--tokens', type=int, default=96)
    p.add_argument('--step', type=int, default=40)
    p.add_argument('--common', type=int, default=60)
    p = parts.add_parser('turns')
    p.add_argument('--max-tokens', type=int, default=24)
    for p in parts.choices.values():
        p.add_argument('--output', required=True)
    args = parser.parse_args()
    started = host()
    result = {'slot': slot, 'turns': turns}[args.part](args)
    result.update(host=started, rss_peak_kib=status_kib('VmHWM'),
                  checkpoint='%s@%s' % (REPO_ID, REVISION))
    text = json.dumps(result, indent=1, default=str).replace(str(Path.home()), '~')
    Path(args.output).write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main()
