"""Seam: row parallelism of the Percorso additivo (#43, ADR 0002).

`inwime.parallel.RowParallel` runs `linear`, `attention` and the BF16 expansion on several
threads, each one on a disjoint range of output rows (of heads and positions for attention, of
elements for the expansion), with no concurrent reduction. Whatever the number of threads, the
outputs have the bits of one call on one thread, the status is the one the first failing range
reports, and no thread is still writing when the call returns.
"""
from array import array
import ctypes
import struct
import threading
import time

import pytest

import tinyqwen
from inwime import gate, ops as operators
from inwime.parallel import RowParallel
from inwime_runtime.core import CheckpointError
from inwime_runtime.math_cpu import NativeMath, ScalarMath

OPS_KERNEL = operators.locate({}) or next(
    (p for p in [tinyqwen.TOOLS.parent/'build'/'libinwime_ops.so'] if p.is_file()), None)
KERNEL = tinyqwen.kernel_path()
THREADS = [1, 2, 3, 4, 8, 16]


def implementations():
    out = {'python': operators.PythonOps()}
    if OPS_KERNEL:
        out['native'] = operators.NativeOps(OPS_KERNEL)
        out['rows'] = operators.NativeRows(OPS_KERNEL)
    return out


IMPLEMENTATIONS = implementations()


@pytest.fixture(params=THREADS)
def pool(request):
    with RowParallel(request.param, min_work=0, min_expand=0) as p:
        yield p


def linear_case(impl, positions=5, rows=11, columns=13, scale=1., cut=True, flag=0):
    w, x = gate._values(rows*columns, 81, scale), gate._values(positions*columns, 82)
    y, cancel = array('d', [0.75])*(positions*rows), ctypes.c_int(flag)
    edges = [0, 2*columns+3, rows*columns] if cut else [0, rows*columns]
    codes = [impl.linear(memoryview(w)[a:b], b-a, x, 0, columns, y, 0, rows, positions, columns, a, cancel)
             for a, b in zip(edges, edges[1:])]
    return codes, y.tobytes()


@pytest.mark.parametrize('name', list(IMPLEMENTATIONS))
@pytest.mark.parametrize('positions', [1, 5, 19])
def test_linear_on_several_threads_gives_the_bits_of_one_call(pool, name, positions):
    impl = IMPLEMENTATIONS[name]
    parallel = pool.operators({'linear': impl})['linear']
    assert linear_case(parallel, positions) == linear_case(impl, positions)
    assert linear_case(parallel, positions, cut=False) == linear_case(impl, positions, cut=False)


@pytest.mark.parametrize('name', list(IMPLEMENTATIONS))
def test_linear_reports_the_status_of_the_first_failing_range(pool, name):
    impl = IMPLEMENTATIONS[name]
    parallel = pool.operators({'linear': impl})['linear']
    codes, _ = linear_case(parallel, scale=1e308)
    assert codes == linear_case(impl, scale=1e308)[0] and operators.NONFINITE in codes
    assert linear_case(parallel, flag=1)[0] == [operators.CANCELLED]*2
    v = array('d', [1.])*8
    assert parallel.linear(v, 4, v, 0, 4, v, 0, 4, 1, 0, 0, ctypes.c_int(0)) == operators.INVALID


def attention_case(impl, positions, first, heads=10, kv_heads=2, dim=8, flag=0):
    kvs, context = kv_heads*dim, first+positions
    q, kv = gate._values(positions*heads*dim, 91), gate._values(2*context*kvs, 92)
    out = array('d', [3.])*(positions*heads*dim+5)
    code = impl.attention(q, 0, heads*dim, positions, first, kv, 0, context*kvs, kvs, heads, kv_heads,
                          dim, out, 5, heads*dim, ctypes.c_int(flag))
    return code, out.tobytes()


@pytest.mark.parametrize('name', ['python', 'native'] if OPS_KERNEL else ['python'])
@pytest.mark.parametrize('positions,first', [(1, 0), (1, 9), (7, 0), (4, 6)])
def test_attention_on_several_threads_gives_the_bits_of_one_call(pool, name, positions, first):
    impl = IMPLEMENTATIONS[name]
    parallel = pool.operators({'attention': impl})['attention']
    assert attention_case(parallel, positions, first) == attention_case(impl, positions, first)
    assert attention_case(parallel, 3, 2, flag=1)[0] == operators.CANCELLED
    assert attention_case(parallel, 2, 1, heads=3)[0] == operators.INVALID


def bf16(count, nonfinite_at=None):
    raw = bytearray()
    for i in range(count):
        word = 0x7f80 if i == nonfinite_at else ((i*40503) % 0x7f00) | ((i & 1) << 15)
        raw += struct.pack('<H', word)
    return raw


@pytest.mark.parametrize('name', ['python'] + (['native'] if KERNEL else []))
def test_expansion_on_several_threads_gives_the_bits_of_one_call(pool, name):
    base = NativeMath(str(KERNEL)) if name == 'native' else ScalarMath()
    math = pool.math(base)
    assert math.name == base.name
    raw, expected, actual = bf16(1001), array('d', [0.])*1003, array('d', [0.])*1003
    base.expand(memoryview(raw), 1001, expected, 2)
    math.expand(memoryview(raw), 1001, actual, 2)
    assert actual.tobytes() == expected.tobytes()
    with pytest.raises(CheckpointError):
        math.expand(memoryview(bf16(1001, nonfinite_at=977)), 1001, actual, 2)


class Slow(operators.PythonOps):
    """Each call sleeps; the first range fails at once. Counts calls still running."""
    name = 'slow'

    def __init__(self, failure):
        self.failure, self.running, self.lock = failure, 0, threading.Lock()

    def linear(self, w, count, x, xo, xs, y, yo, ys, positions, columns, start, cancel):
        with self.lock:
            self.running += 1
        try:
            if start == 0:
                if self.failure == 'raise':
                    raise OverflowError('first range')
                return operators.NONFINITE
            time.sleep(0.05)
            return super().linear(w, count, x, xo, xs, y, yo, ys, positions, columns, start, cancel)
        finally:
            with self.lock:
                self.running -= 1


@pytest.mark.parametrize('failure', ['status', 'raise'])
def test_no_thread_is_still_writing_when_a_failed_call_returns(failure):
    slow = Slow(failure)
    with RowParallel(4, min_work=0) as pool:
        parallel = pool.operators({'linear': slow})['linear']
        w, x, y = array('d', [1.])*64, array('d', [1.])*8, array('d', [0.])*8
        if failure == 'raise':
            with pytest.raises(OverflowError):
                parallel.linear(w, 64, x, 0, 8, y, 0, 8, 1, 8, 0, ctypes.c_int(0))
        else:
            assert parallel.linear(w, 64, x, 0, 8, y, 0, 8, 1, 8, 0, ctypes.c_int(0)) == operators.NONFINITE
        assert slow.running == 0
        assert y[2:] == array('d', [8.])*6      # the other ranges finished their rows


@pytest.mark.parametrize('name', list(IMPLEMENTATIONS))
def test_overlapping_output_rows_are_never_split(pool, name):
    """Output strides shorter than the rows of a call make rows of different positions share
    elements: disjoint rows are no longer disjoint outputs, so the call stays whole (one thread
    defines the result of such a layout, several would race)."""
    impl = IMPLEMENTATIONS[name]
    attention_impl = IMPLEMENTATIONS['native'] if name == 'rows' else impl     # linear only
    split = pool.operators({'linear': impl, 'attention': attention_impl})
    rows, columns, positions, ys = 9, 6, 4, 3
    w, x = gate._values(rows*columns, 111), gate._values(positions*columns, 112)

    def linear(op):
        y = array('d', [0.])*((positions-1)*ys+rows)
        return op.linear(w, rows*columns, x, 0, columns, y, 0, ys, positions, columns, 0, ctypes.c_int(0)), y.tobytes()
    assert linear(split['linear']) == linear(impl)
    heads, dim, kvs, context = 4, 2, 4, 6
    q, kv = gate._values(positions*heads*dim, 113), gate._values(2*context*kvs, 114)

    def attention(op):
        out = array('d', [0.])*((positions-1)*3+heads*dim)
        return op.attention(q, 0, heads*dim, positions, 2, kv, 0, context*kvs, kvs, heads, 2, dim,
                            out, 0, 3, ctypes.c_int(0)), out.tobytes()
    assert attention(split['attention']) == attention(attention_impl)


@pytest.mark.skipif(OPS_KERNEL is None, reason='operator kernel not built (make ops-kernel)')
def test_a_flag_set_while_the_ranges_compute_stops_every_range():
    """The flag is set by the first range while the others are inside the row kernel: every range
    stops at its next row segment, the call reports CANCELLED and returns after all of them."""
    rows, columns, positions, threads = 1600, 2048, 32, 8
    w, x = gate._values(rows*columns, 121), gate._values(positions*columns, 122)
    rows_kernel, cancel = operators.NativeRows(OPS_KERNEL), ctypes.c_int(0)
    started = threading.Barrier(threads)

    class SetsTheFlag(operators.PythonOps):
        name = 'sets-the-flag'

        def linear(self, w, count, *rest):
            started.wait()                   # every range has started
            if rest[-2] == 0:                # the first range (start == 0)
                time.sleep(0.005)            # the others are now inside the kernel
                cancel.value = 1
            return rows_kernel.linear(w, count, *rest)
    y = array('d', [-1.])*(positions*rows)
    with RowParallel(threads, min_work=0) as pool:
        split = pool.operators({'linear': SetsTheFlag()})['linear']
        assert split.linear(w, rows*columns, x, 0, columns, y, 0, rows, positions, columns, 0,
                            cancel) == operators.CANCELLED
    per_range = rows//threads
    untouched = [k for k in range(1, threads) if y[(k+1)*per_range-1] == -1.]
    assert untouched, 'no range stopped before its last row'


@pytest.mark.skipif(OPS_KERNEL is None or KERNEL is None, reason='native kernels not built')
def test_repeated_attention_and_expansion_on_many_threads_never_change_a_bit():
    native = operators.NativeOps(OPS_KERNEL)
    expected = attention_case(native, 32, 300, heads=14, kv_heads=2, dim=64)
    base = NativeMath(str(KERNEL))
    raw, reference = bf16(300001), array('d', [0.])*300001
    base.expand(memoryview(raw), 300001, reference)
    with RowParallel(12, min_work=0, min_expand=0) as pool:
        split, math = pool.operators({'attention': native})['attention'], pool.math(base)
        for _ in range(20):
            assert attention_case(split, 32, 300, heads=14, kv_heads=2, dim=64) == expected
            out = array('d', [0.])*300001
            math.expand(memoryview(raw), 300001, out)
            assert out.tobytes() == reference.tobytes()


@pytest.mark.skipif(OPS_KERNEL is None, reason='operator kernel not built (make ops-kernel)')
def test_repeated_runs_on_many_threads_never_change_a_bit():
    """A race test: Qwen2.5-0.5B gate/up rows (a cut tile of 896 columns), 32 positions."""
    rows, columns, positions = 300, 896, 32
    w, x = gate._values(rows*columns, 101), gate._values(positions*columns, 102)
    rows_kernel, cancel = operators.NativeRows(OPS_KERNEL), ctypes.c_int(0)

    def run(impl):
        y = array('d', [0.])*(positions*rows)
        for a, b in ((0, 77777), (77777, rows*columns)):
            assert impl.linear(memoryview(w)[a:b], b-a, x, 0, columns, y, 0, rows, positions, columns, a,
                               cancel) == operators.OK
        return y.tobytes()
    expected = run(rows_kernel)
    with RowParallel(12, min_work=0, min_expand=0) as pool:
        parallel = pool.operators({'linear': rows_kernel})['linear']
        assert all(run(parallel) == expected for _ in range(40))


def test_the_thread_count_is_validated_and_small_work_stays_on_the_caller():
    for bad in (0, -1, 2.0, True, None):
        with pytest.raises(ValueError):
            RowParallel(bad)
    seen = set()

    class Where(operators.PythonOps):
        def linear(self, *args):
            seen.add(threading.current_thread().name)
            return super().linear(*args)
    with RowParallel(4) as pool:            # default min_work: a tiny call is not split
        parallel = pool.operators({'linear': Where()})['linear']
        w, x, y = array('d', [1.])*64, array('d', [1.])*8, array('d', [0.])*8
        assert parallel.linear(w, 64, x, 0, 8, y, 0, 8, 1, 8, 0, ctypes.c_int(0)) == operators.OK
    assert seen == {threading.current_thread().name}
