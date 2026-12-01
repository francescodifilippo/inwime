"""Seam 1 of #47: the single slot of the prefix KV cache, in process, against a prefill from zero.

The slot keeps one additive session between requests. A request reuses the published prefix
only under the same compatibility key (which includes the Contesto autorizzato) and only for the
tokens that match exactly; whatever it computes must give the bits of a fresh session prefilled
with the whole sequence: the logits of the last position and the whole published KV.
"""
import pytest

import tinyqwen
from inwime.prefix_cache import PrefixSlot
from test_additive import DIVERGING, FIRST, MATHS, Trace, fresh, session, state


@pytest.fixture(scope='module')
def heads(tmp_path_factory):
    return {'untied': tinyqwen.generator('untied').write(tmp_path_factory.mktemp('slot')/'untied')}


def slot(directory, maths):
    return PrefixSlot(lambda: session(directory, maths))


def computed(trace):
    """The positions a call computed, as its trace reports them."""
    return {p for _, p in trace.residuals}


@pytest.mark.parametrize('maths', MATHS, ids='-'.join)
def test_the_same_key_reuses_the_matching_prefix_with_the_bits_of_a_fresh_prefill(heads, maths):
    s, key = slot(heads['untied'], maths), ('context A',)
    try:
        for tokens, reused, positions in [(FIRST, 0, set(range(6))),
                                          (FIRST+[12, 2], 6, {6, 7}),          # the next turn
                                          (DIVERGING, 3, {3, 4, 5, 6})]:       # a diverging prefix
            trace = Trace()
            with s.extend_to(key, tokens, trace=trace) as out:
                assert state(out) == fresh(heads['untied'], tokens, maths)
            assert (s.reused, computed(trace)) == (reused, positions)
    finally:
        s.release()


@pytest.mark.parametrize('maths', MATHS, ids='-'.join)
def test_another_key_never_reuses_and_evicts_what_the_slot_held(heads, maths):
    s = slot(heads['untied'], maths)
    try:
        with s.extend_to(('context A',), FIRST):
            pass
        for key in [('context B',), ('context A',)]:      # A's positions were evicted by B
            trace = Trace()
            with s.extend_to(key, FIRST, trace=trace) as out:
                assert state(out) == fresh(heads['untied'], FIRST, maths)
            assert (s.reused, computed(trace)) == (0, set(range(6)))
        with s.extend_to(('context A',), FIRST+[12, 2]):
            assert s.reused == 6                           # A again holds the slot
    finally:
        s.release()


def test_a_failed_request_under_another_key_still_evicts_what_the_slot_held(heads):
    from concurrent.futures import CancelledError
    from inwime.additive import CancelSignal
    s, cancelled = slot(heads['untied'], MATHS[0]), CancelSignal()
    cancelled.set()
    try:
        with s.extend_to(('context A',), FIRST):
            pass
        with pytest.raises(CancelledError):
            s.extend_to(('context B',), FIRST, cancel_event=cancelled)
        with s.extend_to(('context A',), FIRST):
            assert s.reused == 0
    finally:
        s.release()


def test_the_slot_retains_its_session_until_released(heads):
    opened = []

    def open_session():
        opened.append(session(heads['untied'], MATHS[0]))
        return opened[-1]

    s, key = PrefixSlot(open_session), ('context A',)
    with s.extend_to(key, FIRST):
        pass
    spec = opened[0].spec
    kv = spec.layers*2*opened[0].capacity*spec.kv_width*8       # FP64 K and V of every position
    assert s.retained_bytes == opened[0].plan.total >= kv
    with s.extend_to(('context B',), FIRST):                    # an eviction keeps the memory
        assert s.reused == 0 and s.retained_bytes == opened[0].plan.total and len(opened) == 1
    s.release()
    assert s.retained_bytes == 0 and opened[0].closed
    with s.extend_to(key, FIRST):                               # a new session, empty
        assert s.reused == 0 and len(opened) == 2
    s.release()
