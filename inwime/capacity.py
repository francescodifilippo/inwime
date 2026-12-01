"""Capacity plan of the context (ADR 0001, "Capacità del contesto"; #42).

The context capacity is never assumed: it is the largest number of tokens whose memory plan fits
the budget. The plan of a session at a given capacity is the one its runtime reserves (KV,
activations, accumulators, workspace, metadata, output, weight tile and staging), plus any memory
a cache retains besides the session (`cache`). The single slot of the prefix KV cache (#47) is
that session itself, kept between requests at the planned capacity: it adds nothing to the plan,
and the plan reports it as retained memory. The budget is the application memory the host leaves
at the time of the plan: MemAvailable bounded by the headroom under every cgroup limit (`probe.memory`),
minus a reserve for the transient Python allocations of a request, which no arena accounts. The
capacity is also bounded by the Checkpoint's context and by a configurable upper limit (16,384
tokens for the certified Qwen2.5-0.5B-Instruct, 8,192 for Qwen2.5-7B-Instruct).

When the budget cannot be measured (a cgroup limit whose usage is unreadable, no MemAvailable)
there is no plan and therefore no capacity: `CapacityError`.
"""
from dataclasses import dataclass

from . import evidence

DEFAULT_RESERVE_BYTES = 256*1024**2


class CapacityError(Exception):
    """No context capacity can be planned; the message says what is missing."""


@dataclass(frozen=True)
class CapacityPlan:
    capacity: int               # tokens
    bound: str                  # what limits it: 'memory', 'upper_limit' or 'context'
    context: int                # the Checkpoint's max_position_embeddings
    upper_limit: int | None
    available_bytes: int        # application memory available when planned
    reserve_bytes: int
    cgroup_limit_bytes: int | None
    cgroup_headroom_bytes: int | None
    required: dict              # bytes per category at `capacity`, including 'cache'
    slot_bytes: int = 0         # what the prefix slot keeps between requests

    @property
    def budget_bytes(self):
        return self.available_bytes-self.reserve_bytes

    @property
    def total_bytes(self):
        return sum(self.required.values())

    def describe(self):
        return {'capacity_tokens': self.capacity, 'bound': self.bound, 'context_tokens': self.context,
                'upper_limit_tokens': self.upper_limit, 'available_bytes': self.available_bytes,
                'reserve_bytes': self.reserve_bytes, 'budget_bytes': self.budget_bytes,
                'cgroup_limit_bytes': self.cgroup_limit_bytes,
                'cgroup_headroom_bytes': self.cgroup_headroom_bytes,
                'required_bytes': dict(self.required), 'total_bytes': self.total_bytes,
                'prefix_cache': {'slots': 1 if self.slot_bytes else 0,
                                 'retained_bytes': self.slot_bytes}}


def certified_upper_limit(repo_id, revision):
    """The configured upper limit of a certified Checkpoint at its certified Revisione, else None."""
    return next((t.context_limit for t in evidence.CERTIFICATION_TARGETS
                 if (t.repo_id, t.revision) == (repo_id, revision)), None)


def plan(session_plan, *, context, upper_limit, memory, reserve_bytes=DEFAULT_RESERVE_BYTES,
         retained_bytes=0, prefix_slot=False):
    """The capacity plan. `session_plan(tokens)`: the runtime's memory plan (`core.Plan`) of a
    session of that capacity, non-decreasing in it. `memory`: `probe.memory()`. `retained_bytes`:
    memory a cache keeps besides the session. `prefix_slot`: the session is kept between requests
    as the slot of the prefix cache."""
    available = memory.get('application_available_bytes')
    if available is None:
        bound = memory.get('application_available_upper_bound_bytes')
        raise CapacityError('application memory cannot be measured (MemAvailable or the usage under a '
                            'cgroup limit is unreadable%s): no capacity plan, hence no context capacity'
                            % ('; at most %d bytes' % bound if bound is not None else ''))
    group = memory.get('cgroup') or {}
    budget = available-reserve_bytes      # CapacityPlan.budget_bytes

    def required(tokens):
        """Bytes per category of the session, plus what the prefix cache retains."""
        return dict(session_plan(tokens).required, cache=retained_bytes)

    def fits(tokens):
        return sum(required(tokens).values()) <= budget

    ceiling = context if upper_limit is None else min(context, upper_limit)
    if not fits(1):
        raise CapacityError('a session of one token needs %d bytes%s; the application memory available is '
                            '%d bytes, minus a reserve of %d bytes'
                            % (sum(session_plan(1).required.values()),
                               ' besides %d bytes retained by a cache' % retained_bytes
                               if retained_bytes else '', available, reserve_bytes))
    low, high = 1, ceiling          # fits(low); the answer is in low .. high
    while low < high:
        middle = (low+high+1)//2
        if fits(middle):
            low = middle
        else:
            high = middle-1
    bound = ('memory' if low < ceiling else 'upper_limit' if upper_limit is not None
             and upper_limit < context else 'context')
    at = required(low)
    return CapacityPlan(low, bound, context, upper_limit, available, reserve_bytes,
                        group.get('effective_memory_max'), group.get('headroom_bytes'), at,
                        sum(at.values()) if prefix_slot else 0)
