/* Row kernel of the InWiMe Percorso additivo (#43, ADR 0001 and 0002). Stable C ABI.
 *
 * inwime_rows_linear has the contract of inwime_ops_linear (inwime_ops.h): the `count` weights
 * w[0..count) of the flat matrix starting at element `start`, applied to `positions` input rows,
 * every output element one FP64 sum from 0.0 (or from the partial sum a previous tile left in y)
 * in increasing column order, a nonfinite finished row reported as INWIME_OPS_NONFINITE. Same
 * status codes, same cancellation frequency (one read of *cancel before each row segment, at most
 * positions*columns multiply-adds between two reads), same bytes in y, also after an error.
 * (A call split across threads by inwime/parallel.py keeps the bits of every finished call and
 * the status of a nonfinite output, not the bytes after an error: the other ranges go on.)
 *
 * What changes is the schedule: each pass over a row segment computes 8 positions (then 4, then
 * 1) on independent accumulators, so that the FP64 additions of different positions overlap
 * instead of waiting on one dependency chain. Each accumulator still adds its terms one at a
 * time in column order, and the results are written, and checked, position by position in the
 * reference order. Build without fast-math, without FP contraction (no FMA) and without builtin
 * math: see setup.py and the Makefile.
 *
 * Leaf kernel (ADR 0002): no allocation, no I/O, no thread, no global state. Row parallelism is
 * the caller's: threads call it on disjoint row ranges of one tile (inwime/parallel.py), each
 * writing only the rows of its range. Buffer budget: none beyond the caller's arenas (8
 * accumulators on the stack).
 */
#ifndef INWIME_ROWS_H
#define INWIME_ROWS_H

#include <stddef.h>

#define INWIME_ROWS_ABI_VERSION 1

int inwime_rows_abi_version(void);

int inwime_rows_linear(const double *w, size_t count, const double *x, size_t x_stride,
                       double *y, size_t y_stride, size_t positions, size_t columns, size_t start,
                       const volatile int *cancel);

#endif
