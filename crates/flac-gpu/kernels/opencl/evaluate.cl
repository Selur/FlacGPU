// SPDX-License-Identifier: LGPL-2.1-or-later
// OpenCL prelude and entry point; the algorithm is in common/evaluate_body.h (concatenated in between by the host).

#define FN static
#define GLOBAL __global
#define GLOBAL_RO __global const
#define LOCAL __local
#define PRIVATE
#define BARRIER_LOCAL() barrier(CLK_LOCAL_MEM_FENCE)
#define BARRIER_ALL() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

#include_body

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void evaluate(__global const int *samples, __global const Job *jobs, __global const short *coef_stream,
              __global uint *scratch, __global ulong *results, uint first_job, uint scratch_stride,
              uint min_po, uint max_po, uint exact_all) {
    EVALUATE_LOCALS
    evaluate_body(samples, jobs, coef_stream, scratch, results, first_job, scratch_stride, min_po, max_po,
                  exact_all, get_local_id(0), get_group_id(0), EVALUATE_LOCAL_ARGS);
}
