// SPDX-License-Identifier: LGPL-2.1-or-later
// Metal prelude and entry point; the algorithm is in common/evaluate_body.h (inserted by the host).

#include <metal_stdlib>
using namespace metal;

#define FN static inline
#define GLOBAL device
#define GLOBAL_RO device const
#define LOCAL threadgroup
#define PRIVATE thread
#define BARRIER_LOCAL() threadgroup_barrier(mem_flags::mem_threadgroup)
#define BARRIER_ALL() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)
// Apple GPUs run SIMD groups of 32 consecutive threads of a one-dimensional threadgroup.
#define SIMD_WIDTH 32
#define SHUFFLE_DOWN_U32(value, delta) simd_shuffle_down((uint)(value), (ushort)(delta))

#include_body

struct Params {
    uint first_job;
    uint scratch_stride;
    uint min_po;
    uint max_po;
    uint exact_all;
};

kernel void evaluate(device const int *samples [[buffer(0)]],
                     device const Job *jobs [[buffer(1)]],
                     device uint *scratch [[buffer(2)]],
                     device ulong *results [[buffer(3)]],
                     constant Params &params [[buffer(4)]],
                     device const short *coef_stream [[buffer(5)]],
                     uint lid [[thread_position_in_threadgroup]],
                     uint g [[threadgroup_position_in_grid]]) {
    EVALUATE_LOCALS
    evaluate_body(samples, jobs, coef_stream, scratch, results, params.first_job, params.scratch_stride, params.min_po,
                  params.max_po, params.exact_all, lid, g, EVALUATE_LOCAL_ARGS);
}
