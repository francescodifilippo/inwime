"""Seam: `inwime serve` as a client reaches it over HTTP, served by the real Motore.

The server runs in a guarded subprocess (conftest.py: private HOME, fresh registry, no request
may leave the machine) on a tiny Qwen2 Checkpoint made by the M10 fixture generator
(tinyqwen.py), imported and made active with the ordinary `inwime models` commands. Results
are compared with the Percorso congelato called directly in the test process.
"""
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import hubmodels as hm
import tinyqwen
from serving import Server, assert_openai_error, stream


@pytest.fixture(autouse=True)
def no_request_leaves_the_machine(run):
    yield
    run.check_guard()


@pytest.fixture
def checkpoint(tmp_path):
    return tinyqwen.write(tmp_path/'tiny-qwen2')


@pytest.fixture
def active(run, checkpoint):
    assert run('import', str(checkpoint)).returncode == 0
    used = run('use', str(checkpoint))
    assert used.returncode == 0, used.stderr
    return str(checkpoint)


@pytest.fixture
def server(run, home, active):
    s = Server(run, home)
    yield s
    s.stop()


def test_models_lists_the_active_model_to_an_authenticated_client(server, active, checkpoint):
    weights = sum(f.stat().st_size for f in checkpoint.glob('*.safetensors'))
    assert 'SHA256 check of the weights: %d bytes read' % weights in ''.join(server.banner)
    status, body = server.request('GET', '/v1/models')
    assert status == 200
    assert body['object'] == 'list'
    assert [m['id'] for m in body['data']] == [active]
    assert body['data'][0]['object'] == 'model'


def test_api_key_is_generated_once_private_and_never_printed(run, home, active):
    first = Server(run, home)
    key = first.key
    mode = stat.S_IMODE(first.key_file.stat().st_mode)
    output = first.stop()
    assert mode == 0o600
    assert len(key) >= 32
    assert key not in output
    second = Server(run, home)
    assert second.key == key
    assert second.request('GET', '/v1/models')[0] == 200
    assert key not in second.stop()


SECOND_KEY = 'inwime-' + 'k'*43            # a second Contesto autorizzato, added by the user


def add_key_line(run, home, line):
    """Let a first start generate the key file, then append a line to it; returns the first key."""
    Server(run, home).stop()
    key_file = home/'.local/share/inwime/server/api-key'
    first = key_file.read_text().strip()
    with key_file.open('a') as f:
        f.write(line)
    return first


def test_every_line_of_the_key_file_is_a_key_of_its_own(run, home, active):
    first = add_key_line(run, home, '\n%s\n' % SECOND_KEY)       # blank lines are ignored
    s = Server(run, home)
    try:
        for key in (first, SECOND_KEY):
            assert s.request('GET', '/v1/models', key=key)[0] == 200
        assert s.request('GET', '/v1/models', key=first+SECOND_KEY)[0] == 401
        assert s.request('GET', '/v1/models', key='inwime-'+'x'*43)[0] == 401
    finally:
        output = s.stop()
    assert first not in output and SECOND_KEY not in output
    assert '2 API keys' in output


def test_serve_refuses_a_key_file_with_an_invalid_line(run, home, active):
    first = add_key_line(run, home, 'too-short\n')
    refused = serve_command(run, home)
    assert refused.returncode != 0 and 'listening' not in refused.stdout
    assert 'line 2' in refused.stderr and 'Traceback' not in refused.stderr
    assert first not in refused.stdout+refused.stderr and 'too-short' not in refused.stderr


def test_requests_without_the_right_key_are_rejected_with_401(server):
    for kwargs in ({'auth': False}, {'key': 'wrong-key'}):
        status, body = server.request('GET', '/v1/models', **kwargs)
        assert status == 401
        assert_openai_error(body, 'invalid_api_key')
    assert 'wrong-key' not in server.stop()


def test_completion_is_the_greedy_continuation_of_the_frozen_path(server, active, checkpoint):
    prompt, max_tokens = 't3 t5 t7 t11', 5
    status, body = server.request('POST', '/v1/completions',
                                  {'model': active, 'prompt': prompt, 'max_tokens': max_tokens})
    assert status == 200, body
    reference, tokenizer = tinyqwen.frozen_greedy(checkpoint, prompt, max_tokens)
    generated = reference['generated_ids']
    assert not reference['stopped_on_eos'] and len(generated) == max_tokens
    assert generated == [21, 32, 28, 14, 24]       # known-good literal from the frozen path
    assert body['object'] == 'text_completion' and body['model'] == active
    [choice] = body['choices']
    assert choice['text'] == tokenizer.decode(generated)
    assert choice['finish_reason'] == 'length'
    assert body['usage'] == {'prompt_tokens': 4, 'completion_tokens': max_tokens,
                             'total_tokens': 4+max_tokens}


def test_streamed_completion_sends_the_greedy_tokens_as_they_come(server, active):
    s = stream(server, '/v1/completions', {'model': active, 'prompt': 't3 t5 t7 t11', 'max_tokens': 5,
                                           'stream': True, 'stream_options': {'include_usage': True}})
    assert s.status == 200 and s.events[0][:2] == ('comment', 'keepalive')
    *content, last = s.chunks
    assert all(c['object'] == 'text_completion' for c in s.chunks)
    # The frozen greedy tokens of test_completion_is_the_greedy_continuation_of_the_frozen_path,
    # one chunk per token, then the finish.
    assert [c['choices'][0]['text'] for c in content] == ['t21', ' t32', ' t28', ' t14', ' t24', '']
    assert content[-1]['choices'][0]['finish_reason'] == 'length'
    assert last['choices'] == [] and last['usage'] == {'prompt_tokens': 4, 'completion_tokens': 5,
                                                       'total_tokens': 9}
    assert s.events[-1][:2] == ('data', '[DONE]')


def test_a_stop_sequence_across_tokens_ends_the_completion_without_leaking_into_the_stream(server, active):
    # Greedy continuation of this prompt: t21 t32 t28 t14 t24. The stop spans tokens 2 and 3.
    request = {'model': active, 'prompt': 't3 t5 t7 t11', 'max_tokens': 5, 'stop': ['t32 t28', 'zz']}
    status, body = server.request('POST', '/v1/completions', request)
    assert status == 200, body
    assert body['choices'][0]['text'] == 't21 ' and body['choices'][0]['finish_reason'] == 'stop'
    assert body['usage']['completion_tokens'] == 3
    s = stream(server, '/v1/completions', dict(request, stream=True))
    texts = [c['choices'][0]['text'] for c in s.chunks]
    assert ''.join(texts) == 't21 '
    assert not any('t3' in t for t in texts)          # " t32" was held back, never sent
    assert s.chunks[-1]['choices'][0]['finish_reason'] == 'stop'


def test_any_eos_id_of_generation_config_ends_the_generation(server, active, checkpoint):
    # generation_config.json may list several EOS ids; t35 (greedy after "t2 t33") becomes one.
    (checkpoint/'generation_config.json').write_text(json.dumps({'bos_token_id': 0, 'eos_token_id': [1, 35]}))
    server.stop()
    restarted = Server(server.run, server.home)
    try:
        status, body = restarted.request('POST', '/v1/completions', {'model': active, 'prompt': 't2 t33', 'max_tokens': 6})
        assert status == 200, body
        assert body['choices'][0] == {'text': 't2', 'index': 0, 'logprobs': None, 'finish_reason': 'stop'}
        assert body['usage']['completion_tokens'] == 2
    finally:
        restarted.stop()


def test_completion_stops_at_eos_without_emitting_it(server, active):
    status, body = server.request('POST', '/v1/completions', {'model': active, 'prompt': 't2 t33', 'max_tokens': 6})
    assert status == 200, body
    # Frozen greedy on this fixture: t2 t35 t29 then <|endoftext|> (id 1), well before 6 tokens.
    [choice] = body['choices']
    assert choice['text'] == 't2 t35 t29'
    assert choice['finish_reason'] == 'stop'
    assert body['usage'] == {'prompt_tokens': 2, 'completion_tokens': 4, 'total_tokens': 6}


def capacity_of(server):
    """The context capacity and its bound, as the start-up banner reports the capacity plan."""
    import re
    found = re.search(r'context capacity: (\d+) tokens, bound by (\w+)', ''.join(server.banner))
    assert found, server.banner
    return int(found.group(1)), found.group(2)


def assert_capacity_enforced(server, active, capacity):
    """A request needing capacity+1 positions is refused before inference; one needing exactly
    capacity is served. Positions: prompt + max_tokens - 1 (the last token is never fed back)."""
    prompt = 't3 t5 t7 t11'                       # 4 tokens
    status, body = server.request('POST', '/v1/completions',
                                  {'model': active, 'prompt': prompt, 'max_tokens': capacity-3})
    assert status == 400
    assert_openai_error(body, 'context_length_exceeded')
    assert str(capacity) in body['error']['message']
    status, body = server.request('POST', '/v1/completions',
                                  {'model': active, 'prompt': prompt, 'max_tokens': capacity-4})
    assert status == 200, body


def session_bytes(checkpoint, tokens, path):
    """The memory plan of the Motore's session over the fixture at that capacity, on that path."""
    from inwime.additive import session_plan
    from inwime.engine import tiles
    from inwime.parallel import default_threads
    from inwime.qwen2_tied import qwen2_catalog
    from inwime_runtime.llama import llama_plan
    from inwime_runtime.safetensors_source import SafetensorsSource
    catalog = qwen2_catalog(SafetensorsSource(checkpoint))
    sizes = tiles(path, default_threads())          # the servers of these tests use the default
    if path == 'frozen':
        return llama_plan(catalog, tokens, sizes['tile_elements'], sizes['read_elements'], 'sync').total
    return session_plan(catalog, tokens, **sizes).total


@pytest.mark.parametrize('path', ['additive', 'frozen'])
def test_the_capacity_is_bound_by_the_memory_plan_of_the_active_path(run, home, active, checkpoint, path):
    # Application memory for exactly a 32-token session once the 1 MiB reserve is set aside. The
    # frozen path keeps logits and hidden states for every position: its 32 tokens cost more.
    memory = session_bytes(checkpoint, 32, path)+1024**2
    s = Server(run, home, ('--memory-reserve-mib', '1'),
               env={'INWIME_FAKE_MEMORY_BYTES': str(memory), 'INWIME_COMPUTE_PATH': path})
    try:
        assert capacity_of(s) == (32, 'memory')
        assert_capacity_enforced(s, active, 32)
    finally:
        s.stop()


def test_a_configured_upper_limit_bounds_the_capacity(run, home, active):
    s = Server(run, home, ('--max-context', '16'))
    try:
        assert capacity_of(s) == (16, 'upper_limit')
        assert_capacity_enforced(s, active, 16)
    finally:
        s.stop()


@pytest.mark.parametrize('memory, reason', [('unknown', 'application memory cannot be measured'),
                                            (str(100*1024**2), 'a session of one token needs')])  # below the default reserve
def test_serve_refuses_to_start_without_a_feasible_capacity_plan(run, home, active, memory, reason):
    refused = serve_command(run, home, env={'INWIME_FAKE_MEMORY_BYTES': memory})
    assert refused.returncode == 13, refused.stderr
    assert 'cannot be served' in refused.stderr and reason in refused.stderr
    assert 'Traceback' not in refused.stderr and 'listening' not in refused.stdout


def test_requests_beyond_the_context_are_rejected_before_inference(server, active):
    # The fixture's max_position_embeddings is 64: 4 prompt tokens + 60 fit, + 61 do not.
    status, body = server.request('POST', '/v1/completions',
                                  {'model': active, 'prompt': 't3 t5 t7 t11', 'max_tokens': 61})
    assert status == 400
    assert_openai_error(body, 'context_length_exceeded')
    assert '64' in body['error']['message']
    status, body = server.request('POST', '/v1/completions',
                                  {'model': active, 'prompt': 't3 t5 t7 t11', 'max_tokens': 60})
    assert status == 200, body
    assert body['usage']['prompt_tokens']+body['usage']['completion_tokens'] <= 64


@pytest.mark.parametrize('body, param, code', [
    (b'{not json', None, None),
    ({'prompt': 't3'}, 'model', None),
    ({'prompt': ['t3', 't5']}, 'prompt', None),
    ({'prompt': 't3', 'max_tokens': 0}, 'max_tokens', None),
    ({'prompt': 't3', 'max_tokens': True}, 'max_tokens', None),
    ({'prompt': 't3', 'max_completion_tokens': -1}, 'max_completion_tokens', None),
    ({'prompt': 't3', 'max_tokens': 2, 'max_completion_tokens': 3}, 'max_completion_tokens', None),
    ({'prompt': 't3', 'logit_bias': {'5': 100}}, 'logit_bias', 'unsupported_parameter'),
    ({'prompt': 't3', 'stream': 'yes'}, 'stream', None),
    ({'prompt': 't3', 'temperature': 2.5}, 'temperature', None),
    ({'prompt': 't3', 'n': 2}, 'n', 'unsupported_parameter'),
])
def test_invalid_completion_requests_get_400(server, active, body, param, code):
    if isinstance(body, dict) and param != 'model':
        body = dict(body, model=active)
    status, reply = server.request('POST', '/v1/completions', body)
    assert status == 400
    assert_openai_error(reply, code)
    assert reply['error']['type'] == 'invalid_request_error'
    assert reply['error']['param'] == param


def test_max_completion_tokens_limits_the_completion(server, active):
    status, body = server.request('POST', '/v1/completions',
                                  {'model': active, 'prompt': 't3 t5 t7 t11', 'max_completion_tokens': 2})
    assert status == 200, body
    assert (body['choices'][0]['text'], body['choices'][0]['finish_reason']) == ('t21 t32', 'length')


def test_greedy_parameters_at_their_greedy_values_are_accepted(server, active):
    status, body = server.request('POST', '/v1/completions', {
        'model': active, 'prompt': 't2 t33', 'max_tokens': 6, 'temperature': 0, 'top_p': 1.0, 'n': 1,
        'stream': False})
    assert status == 200, body
    assert body['choices'][0]['text'] == 't2 t35 t29'


def test_unknown_model_and_endpoint_get_404(server, active):
    status, body = server.request('POST', '/v1/completions', {'model': 'acme/other', 'prompt': 't3'})
    assert status == 404
    assert_openai_error(body, 'model_not_found')
    status, body = server.request('GET', '/v1/nowhere')
    assert status == 404
    assert_openai_error(body)
    # Without the key, nothing about the routes is disclosed.
    assert server.request('GET', '/v1/nowhere', auth=False)[0] == 401
    assert server.request('GET', '/v1/completions', auth=False)[0] == 401
    status, body = server.request('GET', '/v1/completions')
    assert status == 405
    assert_openai_error(body, 'method_not_allowed')


def test_engine_failure_gets_500_and_the_server_keeps_serving(server, active, checkpoint):
    shard = next(checkpoint.glob('model-00001-*.safetensors'))
    st = shard.stat()
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns+10**9))   # same bytes, new identity
    status, body = server.request('POST', '/v1/completions', {'model': active, 'prompt': 't3', 'max_tokens': 2})
    assert status == 500
    assert_openai_error(body, 'checkpoint_changed')
    assert body['error']['type'] == 'server_error'
    assert str(checkpoint) not in body['error']['message']
    assert server.request('GET', '/v1/models')[0] == 200


def test_an_engine_failure_during_a_stream_ends_it_with_an_error_event(server, active, checkpoint):
    shard = next(checkpoint.glob('model-00001-*.safetensors'))
    st = shard.stat()
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns+10**9))
    s = stream(server, '/v1/completions', {'model': active, 'prompt': 't3', 'max_tokens': 2, 'stream': True})
    assert s.status == 200 and s.events[0][:2] == ('comment', 'keepalive')
    [data] = s.chunks
    assert_openai_error(data, 'checkpoint_changed')
    assert str(checkpoint) not in data['error']['message']
    assert s.events[-1][:2] == ('data', '[DONE]')


def test_concurrent_requests_each_get_their_own_frozen_result(server, active, checkpoint):
    from concurrent.futures import ThreadPoolExecutor
    prompts = ['t3 t5 t7 t11', 't2 t33', 't9 t4', 't3 t5 t7 t11']
    with ThreadPoolExecutor(len(prompts)) as pool:
        replies = list(pool.map(lambda p: server.request(
            'POST', '/v1/completions', {'model': active, 'prompt': p, 'max_tokens': 5}), prompts))
    for prompt, (status, body) in zip(prompts, replies):
        assert status == 200, body
        reference, tokenizer = tinyqwen.frozen_greedy(checkpoint, prompt, 5)
        ids = reference['generated_ids']
        assert body['choices'][0]['text'] == tokenizer.decode(ids[:-1] if reference['stopped_on_eos'] else ids)


def serve_command(run, home, *args, env=None):
    return subprocess.run([sys.executable, '-m', 'inwime', 'serve', '--port', '0', *args], capture_output=True,
                          text=True, env=run.environment(env=env), cwd=home, timeout=60)


def test_a_non_loopback_address_needs_an_explicit_choice(run, home, active):
    refused = serve_command(run, home, '--host', '0.0.0.0')
    assert refused.returncode == 2
    assert 'loopback' in refused.stderr and 'listening' not in refused.stdout


def test_serve_without_an_active_model_refuses_to_start(run, home):
    refused = serve_command(run, home)
    assert refused.returncode == 3
    assert 'inwime models use' in refused.stderr


def test_serve_refuses_a_key_file_other_users_can_read(run, home, active):
    Server(run, home).stop()
    key_file = home/'.local/share/inwime/server/api-key'
    key_file.chmod(0o644)
    refused = serve_command(run, home)
    assert refused.returncode != 0
    assert 'chmod 600' in refused.stderr
    assert key_file.read_text().strip() not in refused.stdout+refused.stderr


@pytest.mark.parametrize('config, reason', [({'tie_word_embeddings': True}, 'tying'), ({}, 'tokenizer')])
def test_serve_refuses_a_checkpoint_it_cannot_run(run, home, tmp_path, config, reason):
    # Tied config with a serialized lm_head.weight: refused, its bytes are never assumed equal to
    # the embedding's (#38 serves the tied head only when stored once). No config change: the bare
    # fixture, which has no tokenizer files.
    fixture = tinyqwen.generator()
    directory = fixture.write(tmp_path/'unservable', config=dict(fixture.CONFIG, **config))
    assert run('import', str(directory)).returncode == 0
    assert run('use', str(directory)).returncode == 0
    refused = serve_command(run, home)
    assert refused.returncode == 13, refused.stderr
    assert 'cannot be served' in refused.stderr and reason in refused.stderr
    assert 'Traceback' not in refused.stderr and 'listening' not in refused.stdout


def test_one_coordinatore_per_process(checkpoint, monkeypatch):
    from inwime.engine import Coordinatore
    monkeypatch.setenv('INWIME_CPU_KERNEL', 'off')
    first = Coordinatore('tiny', checkpoint)
    try:
        with pytest.raises(RuntimeError, match='already exists'):
            Coordinatore('tiny', checkpoint)
        reply = first.generate(first.prepare_completion('t2 t33', 6, {})).future.result(timeout=60)
        assert (reply['text'], reply['finish_reason']) == ('t2 t35 t29', 'stop')
    finally:
        first.close()
    Coordinatore('tiny', checkpoint).close()      # free again once the first one is closed


def install_from_hub(run, hub, checkpoint, repo_id='acme/tiny-qwen2-m10'):
    """The same Checkpoint as published on a Hub: weights, index, config and tokenizer, without
    InWiMe's own descriptor. Installed into the Hugging Face cache, then made active."""
    files = {f.name: f.read_bytes() for f in checkpoint.iterdir()
             if f.name not in ('safetensors.json', 'provenance.json')}
    hub.add(hm.repo(repo_id, files, revision=hm.sha(37)))
    model_id = '%s@%s' % (repo_id, hm.sha(37))
    installed = run('install', model_id, '--yes', free=500*1024**3)
    assert installed.returncode == 0, installed.stderr
    used = run('use', model_id)
    assert used.returncode == 0, used.stderr
    return model_id


def test_an_installed_checkpoint_is_served_like_the_imported_one(run, hub, home, checkpoint):
    model_id = install_from_hub(run, hub, checkpoint)
    server = Server(run, home)
    try:
        weights = sum(f.stat().st_size for f in checkpoint.glob('*.safetensors'))
        assert 'SHA256 check of the weights: %d bytes read' % weights in ''.join(server.banner)
        assert [m['id'] for m in server.request('GET', '/v1/models')[1]['data']] == [model_id]
        for prompt in ('t3 t5 t7 t11', 't2 t33'):
            status, body = server.request('POST', '/v1/completions',
                                          {'model': model_id, 'prompt': prompt, 'max_tokens': 5})
            assert status == 200, body
            reference, tokenizer = tinyqwen.frozen_greedy(checkpoint, prompt, 5)
            ids = reference['generated_ids']
            assert body['choices'][0]['text'] == tokenizer.decode(ids[:-1] if reference['stopped_on_eos'] else ids)
            assert body['usage']['completion_tokens'] == len(ids)
    finally:
        server.stop()
    # Serving wrote nothing into the Hugging Face cache.
    snapshot = home/'.cache/huggingface/hub/models--acme--tiny-qwen2-m10/snapshots'/hm.sha(37)
    assert sorted(f.name for f in snapshot.iterdir()) == sorted(
        f.name for f in checkpoint.iterdir() if f.name not in ('safetensors.json', 'provenance.json'))


def share_blobs(hub_cache, repo_dir):
    """Move every weight blob of a repository into the cache-wide shared store, as
    huggingface_hub (2.x) does for files it downloads through Xet: `<cache>/blobs/<2 hex>/<xet hash>`
    holds the file and the per-repository blob becomes a relative link to it. The fake Hub has
    no Xet, so the layout is recreated here; the name stands in for the Xet hash."""
    for blob in (repo_dir/'blobs').iterdir():
        if blob.stat().st_size < 1024:
            continue
        xet = hashlib.sha256(b'xet:'+blob.name.encode()).hexdigest()
        shared = hub_cache/'blobs'/xet[:2]/xet
        shared.parent.mkdir(parents=True, exist_ok=True)
        blob.rename(shared)
        blob.symlink_to('../../blobs/%s/%s' % (xet[:2], xet))


def test_an_installed_checkpoint_in_the_shared_blob_store_is_served(run, hub, home, checkpoint):
    model_id = install_from_hub(run, hub, checkpoint)
    hub_cache = home/'.cache/huggingface/hub'
    share_blobs(hub_cache, hub_cache/'models--acme--tiny-qwen2-m10')
    server = Server(run, home)
    try:
        weights = sum(f.stat().st_size for f in checkpoint.glob('*.safetensors'))
        assert 'SHA256 check of the weights: %d bytes read' % weights in ''.join(server.banner)
        status, body = server.request('POST', '/v1/completions',
                                      {'model': model_id, 'prompt': 't3 t5 t7 t11', 'max_tokens': 5})
        assert status == 200, body
        reference, tokenizer = tinyqwen.frozen_greedy(checkpoint, 't3 t5 t7 t11', 5)
        assert body['usage']['completion_tokens'] == len(reference['generated_ids'])
    finally:
        server.stop()


def test_a_shared_blob_link_leaving_the_store_is_refused(run, hub, home, checkpoint, tmp_path):
    install_from_hub(run, hub, checkpoint)
    repo_dir = home/'.cache/huggingface/hub/models--acme--tiny-qwen2-m10'
    blob = max((repo_dir/'blobs').iterdir(), key=lambda b: b.stat().st_size)
    outside = tmp_path/'elsewhere'
    blob.rename(outside)
    blob.symlink_to(outside)
    refused = serve_command(run, home)
    assert refused.returncode == 13, refused.stderr
    assert 'shared blob store' in refused.stderr
    assert 'listening' not in refused.stdout and 'Traceback' not in refused.stderr


def test_a_changed_installed_blob_gets_500_until_restart(run, hub, home, checkpoint):
    model_id = install_from_hub(run, hub, checkpoint)
    server = Server(run, home)
    try:
        blob = next((home/'.cache/huggingface/hub/models--acme--tiny-qwen2-m10/snapshots'/hm.sha(37))
                    .glob('model-00002-*.safetensors')).resolve()
        st = blob.stat()
        os.utime(blob, ns=(st.st_atime_ns, st.st_mtime_ns+10**9))
        status, body = server.request('POST', '/v1/completions', {'model': model_id, 'prompt': 't3', 'max_tokens': 2})
        assert status == 500
        assert_openai_error(body, 'checkpoint_changed')
    finally:
        server.stop()


def test_an_installed_shard_relinked_to_another_blob_is_refused(run, hub, home, checkpoint):
    install_from_hub(run, hub, checkpoint)
    snapshot = home/'.cache/huggingface/hub/models--acme--tiny-qwen2-m10/snapshots'/hm.sha(37)
    first, second = sorted(snapshot.glob('model-*.safetensors'))[:2]
    target = os.readlink(second)
    first.unlink()
    first.symlink_to(target)
    refused = serve_command(run, home)
    assert refused.returncode == 13, refused.stderr
    assert 'listening' not in refused.stdout and 'Traceback' not in refused.stderr


def additive_completion(run, home, active, env):
    s = Server(run, home, env=env)
    try:
        status, body = s.request('POST', '/v1/completions', {'model': active, 'prompt': 't3 t5 t7 t11',
                                                             'max_tokens': 5, 'inwime_diagnostics': True})
    finally:
        s.stop()
    assert status == 200, body
    return body['inwime']['completion_token_ids'], body['inwime']['computation']


@pytest.mark.parametrize('kernels', ['python', 'native'])
def test_the_motore_serves_the_frozen_tokens_through_the_percorso_additivo(run, home, active, kernels):
    env = tinyqwen.kernel_env() if kernels == 'native' else {}
    if kernels == 'native' and 'INWIME_OPS_KERNEL' not in env:
        pytest.skip('operator kernel not built (make ops-kernel)')
    tokens, computation = additive_completion(run, home, active, env)
    assert tokens == [21, 32, 28, 14, 24]          # the frozen greedy literal above
    assert computation['path'] == 'percorso additivo'
    expected = 'c-fp64-ordered-ops' if kernels == 'native' else 'python-fp64'
    assert computation['operators'].pop('linear') == ('c-fp64-rows' if kernels == 'native' else 'python-fp64')
    assert set(computation['operators'].values()) == {expected}
    assert computation['block_positions'] >= 1
    assert computation['threads'] >= 1


@pytest.mark.parametrize('threads', ['1', '3'])
def test_the_configured_threads_serve_the_frozen_tokens(run, home, active, threads):
    env = tinyqwen.kernel_env()
    s = Server(run, home, ('--threads', threads), env=env)
    try:
        assert any('row parallelism: %s thread' % threads in line for line in s.banner), s.banner
        status, body = s.request('POST', '/v1/completions', {'model': active, 'prompt': 't3 t5 t7 t11',
                                                             'max_tokens': 5, 'inwime_diagnostics': True})
    finally:
        s.stop()
    assert status == 200, body
    assert body['inwime']['completion_token_ids'] == [21, 32, 28, 14, 24]
    assert body['inwime']['computation']['threads'] == int(threads)


def test_an_operator_that_fails_the_gate_is_served_by_the_python_reference(run, home, active, tmp_path):
    import shutil
    if shutil.which('cc') is None:
        pytest.skip('no C compiler')
    root = Path(__file__).resolve().parents[1]
    source = (root/'native/inwime_ops.c').read_text().replace(        # reversed sum, linear only
        'for (size_t j = 0; j < number; ++j) total += w[i+j]*xp[j];',
        'for (size_t j = number; j-- > 0;) total += w[i+j]*xp[j];')
    (tmp_path/'ops.c').write_text(source)
    subprocess.run(['cc', '-O2', '-std=c11', '-fPIC', '-shared', '-ffp-contract=off', '-fno-builtin',
                    '-I', str(root/'native'), str(tmp_path/'ops.c'), '-o', str(tmp_path/'libops.so'), '-lm'],
                   check=True)
    tokens, computation = additive_completion(run, home, active, {'INWIME_OPS_KERNEL': str(tmp_path/'libops.so')})
    assert tokens == [21, 32, 28, 14, 24]
    assert computation['operators']['linear'] == 'python-fp64'
    assert computation['operators']['attention'] == 'c-fp64-ordered-ops'


def test_the_rollback_switch_serves_the_same_tokens_through_the_percorso_congelato(run, home, active):
    tokens, computation = additive_completion(run, home, active, {'INWIME_COMPUTE_PATH': 'frozen'})
    assert tokens == [21, 32, 28, 14, 24]
    assert computation['path'] == 'percorso congelato' and 'operators' not in computation
    assert computation['threads'] == 1


# -- prefix KV cache (#47) --------------------------------------------------------------------
#
# After a request of 3 tokens the slot holds its prompt and the first 2 generated tokens (the last
# one is never fed back). 't3 t5 t7 t11' gives 21 32 28 (the frozen literal above), so the next
# turn keeps its 4 prompt tokens and the divergent one keeps 't3 t5'.

TURNS = [('t3 t5 t7 t11', 0), ('t3 t5 t7 t11 t2 t33', 4), ('t3 t5 t9', 2)]


def turn(server, checkpoint, prompt, key=None):
    """One request of 3 tokens: checks they are the frozen greedy ones, returns `prefix_cache`."""
    status, body = server.request('POST', '/v1/completions', {
        'model': str(checkpoint), 'prompt': prompt, 'max_tokens': 3, 'inwime_diagnostics': True}, key=key)
    assert status == 200, body
    reference, _ = tinyqwen.frozen_greedy(checkpoint, prompt, 3)
    assert body['inwime']['completion_token_ids'] == reference['generated_ids'][:3]
    return body['inwime']['prefix_cache']


def test_the_turns_of_one_key_reuse_their_exact_prefix_with_the_frozen_tokens(server, active, checkpoint):
    for prompt, reused in TURNS:
        assert turn(server, checkpoint, prompt) == {'enabled': True, 'reused_tokens': reused}


def test_another_key_never_reuses_what_one_key_left(run, home, active, checkpoint):
    first_key = add_key_line(run, home, SECOND_KEY+'\n')
    s = Server(run, home)
    try:
        prompt = TURNS[0][0]
        assert turn(s, checkpoint, prompt, key=first_key)['reused_tokens'] == 0
        assert turn(s, checkpoint, prompt, key=SECOND_KEY)['reused_tokens'] == 0
        assert turn(s, checkpoint, prompt, key=first_key)['reused_tokens'] == 0    # evicted by the second
        assert turn(s, checkpoint, prompt, key=first_key)['reused_tokens'] == 3
    finally:
        s.stop()


@pytest.mark.parametrize('args, env', [(('--no-prefix-cache',), {}), ((), {'INWIME_COMPUTE_PATH': 'frozen'})])
def test_reuse_can_be_disabled_and_the_frozen_path_never_reuses(run, home, active, checkpoint, args, env):
    s = Server(run, home, args, env=env)
    try:
        assert 'prefix cache: off' in ''.join(s.banner)
        for prompt, _ in TURNS[:2]:
            assert turn(s, checkpoint, prompt) == {'enabled': False, 'reused_tokens': 0}
    finally:
        s.stop()


def test_the_banner_reports_the_memory_the_slot_retains(run, home, active, checkpoint):
    import re
    s = Server(run, home)
    try:
        found = re.search(r'prefix cache: 1 slot, retains (\d+) bytes', ''.join(s.banner))
        assert found, s.banner
        capacity, _ = capacity_of(s)
        assert int(found.group(1)) == session_bytes(checkpoint, capacity, 'additive')
    finally:
        s.stop()


def test_a_file_changed_under_the_retained_slot_gets_500_until_restart(server, active, checkpoint):
    assert turn(server, checkpoint, TURNS[0][0])['reused_tokens'] == 0
    shard = next(checkpoint.glob('model-00001-*.safetensors'))
    st = shard.stat()
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns+10**9))   # same bytes, new identity
    for _ in range(2):
        status, body = server.request('POST', '/v1/completions', {'model': active, 'prompt': TURNS[0][0],
                                                                 'max_tokens': 2})
        assert status == 500
        assert_openai_error(body, 'checkpoint_changed')
