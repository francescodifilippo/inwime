/* Row kernel of the Percorso additivo; contract in inwime_rows.h.
 * Outside src/, as inwime_ops.c: the M10 protocol (gate H) pins that whole tree.
 */
#include "inwime_rows.h"
#include "inwime_ops.h"

#include <float.h>
#include <math.h>

_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && FLT_RADIX == 2, "IEEE binary64 required");

int inwime_rows_abi_version(void) { return INWIME_ROWS_ABI_VERSION; }

/* total[k] += w[j]*x[k*xs + j] for j = 0 .. number-1, in that order, for each of N positions.
 * N is a constant, so the accumulators stay in registers and the N chains are independent. */
#define DOTS(N)                                                                                  \
    static void dots##N(const double *w, size_t number, const double *x, size_t xs,            \
                        double *total) {                                                       \
        double a[N];                                                                           \
        for (size_t k = 0; k < N; ++k) a[k] = total[k];                                        \
        for (size_t j = 0; j < number; ++j) {                                                  \
            double wj = w[j];                                                                  \
            for (size_t k = 0; k < N; ++k) a[k] += wj*x[k*xs+j];                               \
        }                                                                                      \
        for (size_t k = 0; k < N; ++k) total[k] = a[k];                                        \
    }
DOTS(8)
DOTS(4)
DOTS(1)

int inwime_rows_linear(const double *w, size_t count, const double *x, size_t x_stride,
                       double *y, size_t y_stride, size_t positions, size_t columns, size_t start,
                       const volatile int *cancel) {
    if (!columns) return INWIME_OPS_INVALID;
    /* With y_stride 0 every position accumulates into one element: position p+1 starts from what
     * p wrote, so positions are taken one at a time, as in the reference. */
    size_t widest = y_stride || positions < 2 ? 8 : 1;
    size_t row = start / columns, column = start % columns, i = 0;
    double total[8];
    while (i < count) {
        if (cancel && *cancel) return INWIME_OPS_CANCELLED;
        size_t number = columns-column;
        if (number > count-i) number = count-i;
        int finished = column+number == columns;
        for (size_t p = 0; p < positions;) {
            size_t left = positions-p;
            size_t n = left >= 8 && widest >= 8 ? 8 : left >= 4 && widest >= 4 ? 4 : 1;
            double *target = y + p*y_stride + row;
            for (size_t k = 0; k < n; ++k) total[k] = column ? target[k*y_stride] : 0.;
            const double *xp = x + p*x_stride + column;
            if (n == 8) dots8(w+i, number, xp, x_stride, total);
            else if (n == 4) dots4(w+i, number, xp, x_stride, total);
            else dots1(w+i, number, xp, x_stride, total);
            /* Written and checked in the reference order: after an overflow, the same bytes. */
            for (size_t k = 0; k < n; ++k) {
                target[k*y_stride] = total[k];
                if (finished && !isfinite(total[k])) return INWIME_OPS_NONFINITE;
            }
            p += n;
        }
        i += number;
        column += number;
        if (column == columns) {
            ++row;
            column = 0;
        }
    }
    return INWIME_OPS_OK;
}
