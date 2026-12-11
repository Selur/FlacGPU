// SPDX-License-Identifier: LGPL-2.1-or-later
// OpenCL prelude and entry point; the algorithm is in common/evaluate_body.h (concatenated in between by the host).

#define FN static
#define GLOBAL __global
#define GLOBAL_RO __global const
#define LOCAL __local
#define PRIVATE
#define BARRIER_LOCAL() barrier(CLK_LOCAL_MEM_FENCE)
#define BARRIER_ALL() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

#ifdef NVIDIA_SHUFFLE
// NVIDIA: work-items lid, lid + 1, ... of an aligned block of 32 form one warp; shuffle via inline PTX.
#define SIMD_WIDTH 32
static inline uint shfl_down_u32(uint value, uint delta) {
    uint r;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(value), "r"(delta));
    return r;
}
#define SHUFFLE_DOWN_U32(value, delta) shfl_down_u32((uint)(value), (uint)(delta))
#endif

#include_body

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void evaluate(__global const int *samples, __global const Job *jobs, __global const short *coef_stream,
              __global uint *scratch, __global ulong *results, uint first_job, uint scratch_stride,
              uint min_po, uint max_po, uint exact_all) {
    EVALUATE_LOCALS
    evaluate_body(samples, jobs, coef_stream, scratch, results, first_job, scratch_stride, min_po, max_po,
                  exact_all, get_local_id(0), get_group_id(0), EVALUATE_LOCAL_ARGS);
}
