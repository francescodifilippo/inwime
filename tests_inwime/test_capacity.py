"""Seam 2 of #42: the capacity plan (ADR 0001, "Capacità del contesto").

The context capacity of a session is the largest number of tokens whose memory plan (KV,
activations, accumulators, workspace, metadata, output, prefix cache) fits the application memory
the host leaves, under every cgroup limit, minus a reserve; never above the configured upper limit
or the Checkpoint's context. Without a measurable budget there is no plan, hence no capacity.
"""
from types import SimpleNamespace

import pytest

from fakehost import FakeHost, GIB
from inwime import capacity, probe
from inwime.additive import session_plan
from inwime_runtime.llama import LlamaSpec

MIB = 1024**2

# Geometry of the two certified Checkpoints (their config.json at the certified Revisioni).
QWEN25_05B = LlamaSpec(896, 4864, 24, 14, 2, 151936, 32768, 1e-6, 1000000.0)
QWEN25_7B = LlamaSpec(3584, 18944, 28, 28, 4, 152064, 32768, 1e-6, 1000000.0)


def additive(spec, bootstrap_bytes=4*MIB):
    """The plan of the Motore's additive session over a catalog of this geometry."""
    catalog = SimpleNamespace(spec=spec, bootstrap_bytes=bootstrap_bytes)
    return lambda tokens: session_plan(catalog, tokens)


def host_memory(tmp_path, *, available, limit=None, current=None):
    host = FakeHost(tmp_path)
    host.write('/proc/meminfo', 'MemTotal: %d kB\nMemAvailable: %d kB\n' % (16*GIB//1024, available//1024))
    host.write('/sys/fs/cgroup/user.slice/app.scope/memory.max', '%s\n' % (limit or 'max'))
    if current is not None:
        host.write('/sys/fs/cgroup/user.slice/app.scope/memory.current', '%d\n' % current)
    return probe.memory(host.root)


def test_the_7b_at_its_upper_limit_is_not_assumed_feasible_under_a_2_gib_cgroup(tmp_path):
    memory = host_memory(tmp_path, available=12*GIB, limit=2*GIB, current=300*MIB)
    plan = capacity.plan(additive(QWEN25_7B), context=32768, upper_limit=8192, memory=memory,
                         reserve_bytes=256*MIB)
    assert plan.bound == 'memory' and 0 < plan.capacity < 8192
    assert plan.budget_bytes == 2*GIB-300*MIB-256*MIB          # the cgroup headroom, not MemAvailable
    assert plan.cgroup_limit_bytes == 2*GIB
    # 1.88 GB of KV for 8192 tokens (ADR 0001): 229,376 bytes per token.
    assert plan.required['kv'] == plan.capacity*229376
    assert plan.total_bytes <= plan.budget_bytes


def test_the_capacity_is_the_largest_that_fits_the_budget(tmp_path):
    memory = host_memory(tmp_path, available=1*GIB)
    plan = capacity.plan(additive(QWEN25_05B), context=32768, upper_limit=16384, memory=memory,
                         reserve_bytes=256*MIB)
    assert plan.bound == 'memory'
    assert plan.budget_bytes == 768*MIB
    assert plan.total_bytes <= plan.budget_bytes < additive(QWEN25_05B)(plan.capacity+1).total
    # 49,152 bytes of KV per token for the 0.5B: 805 MB at 16,384 tokens.
    assert plan.required['kv'] == plan.capacity*49152


def test_the_upper_limit_or_the_context_bound_the_capacity_when_memory_allows(tmp_path):
    memory = host_memory(tmp_path, available=12*GIB)
    plan = capacity.plan(additive(QWEN25_05B), context=32768, upper_limit=16384, memory=memory,
                         reserve_bytes=256*MIB)
    assert (plan.capacity, plan.bound) == (16384, 'upper_limit')
    assert plan.required['kv'] == 805306368
    plan = capacity.plan(additive(QWEN25_05B), context=32768, upper_limit=None, memory=memory,
                         reserve_bytes=256*MIB)
    assert (plan.capacity, plan.bound) == (32768, 'context')


def test_the_plan_reports_every_category_and_the_retained_prefix_cache(tmp_path):
    memory = host_memory(tmp_path, available=1*GIB)
    plan = capacity.plan(additive(QWEN25_05B), context=32768, upper_limit=16384, memory=memory,
                         reserve_bytes=256*MIB, retained_bytes=100*MIB)
    assert {'kv', 'activations', 'accumulators', 'workspace', 'metadata', 'output', 'cache'} <= set(plan.required)
    assert plan.required['cache'] == 100*MIB
    assert plan.total_bytes == sum(plan.required.values()) <= plan.budget_bytes
    assert plan.required['kv'] == plan.capacity*49152 < (768-100)*MIB
    described = plan.describe()
    assert described['capacity_tokens'] == plan.capacity and described['bound'] == 'memory'
    assert described['required_bytes']['cache'] == 100*MIB


def test_without_a_measurable_budget_there_is_no_capacity(tmp_path):
    # A cgroup limit whose usage is unreadable: the headroom, hence the budget, is unknown.
    memory = host_memory(tmp_path, available=8*GIB, limit=2*GIB)
    with pytest.raises(capacity.CapacityError, match='application memory'):
        capacity.plan(additive(QWEN25_05B), context=32768, upper_limit=16384, memory=memory,
                      reserve_bytes=256*MIB)


def test_a_budget_below_one_token_is_refused_with_the_missing_bytes(tmp_path):
    memory = host_memory(tmp_path, available=260*MIB)      # 4 MiB once the reserve is set aside
    with pytest.raises(capacity.CapacityError, match='bytes') as error:
        capacity.plan(additive(QWEN25_7B), context=32768, upper_limit=8192, memory=memory,
                      reserve_bytes=256*MIB)
    assert 'reserve' in str(error.value)


def test_the_certified_checkpoints_carry_their_upper_limits():
    limit = capacity.certified_upper_limit
    assert limit('Qwen/Qwen2.5-0.5B-Instruct', '7ae557604adf67be50417f59c2c2f167def9a775') == 16384
    assert limit('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28') == 8192
    assert limit('Qwen/Qwen2.5-7B-Instruct', '0'*40) is None                   # another Revisione
    assert limit(None, None) is None                                           # an imported directory


def test_the_prefix_slot_retains_the_session_at_capacity_and_adds_nothing_besides_it(tmp_path):
    memory = host_memory(tmp_path, available=1*GIB)
    off = capacity.plan(additive(QWEN25_05B), context=32768, upper_limit=16384, memory=memory,
                        reserve_bytes=256*MIB)
    on = capacity.plan(additive(QWEN25_05B), context=32768, upper_limit=16384, memory=memory,
                       reserve_bytes=256*MIB, prefix_slot=True)
    assert on.capacity == off.capacity and on.required == off.required      # the slot is the session
    assert on.slot_bytes == on.total_bytes > on.capacity*49152          # its KV and the rest
    assert on.describe()['prefix_cache'] == {'slots': 1, 'retained_bytes': on.total_bytes}
    assert off.describe()['prefix_cache'] == {'slots': 0, 'retained_bytes': 0}
