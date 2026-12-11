// SPDX-License-Identifier: LGPL-2.1-or-later
// Exact residual-section size of FLAC predictor candidates: one work-group (threadgroup) per candidate.
// Integer-only port of flac_core::encoding::rice::RiceScratch::choose (uncapped); results must match it bit for bit.
// Shared by the OpenCL and Metal backends. The including prelude defines WG and the address-space and
// barrier macros FN, GLOBAL, GLOBAL_RO, LOCAL, PRIVATE, BARRIER_LOCAL() and BARRIER_ALL(). A prelude may also
// define SIMD_WIDTH and SHUFFLE_DOWN_U32(value, delta) (lane i reads lane i + delta of its SIMD group) when work-items
// lid, lid + 1, ... of an aligned block of SIMD_WIDTH form one SIMD group.

#define MAX_PARTS 256
#define LEVELS (2 * MAX_PARTS - 1)
#define MAX_RICE 30u
#define MAX_RICE_METHOD0 14u
#define INVALID 0xFFFFFFFFFFFFFFFFUL
#define ESCAPED 0x80u

typedef struct {
    uint offset;     // first sample of the candidate's signal in `samples`
    uint coef_start; // first coefficient of the candidate in `coef_stream`
    uint n;          // block size
    uint packed;     // order (bits 0-7), quantization shift (8-15), narrow (16): (sum|c| + 1) * max|x| < 2^31,
                     // so 32-bit arithmetic is exact
} Job;

// floor(log2(floor(sum / n))) for sum >= n, else 0; without a 64-bit division.
FN uint mean_log2(ulong sum, ulong n) {
    if (sum < n) return 0;
    uint d = (uint)(clz(n) - clz(sum));
    return (n << d) <= sum ? d : d - 1;
}

// Rice parameter with the lowest estimate n*(k+1) + (sum >> k); ties keep the lower k.
FN uint estimate_param(ulong sum, ulong n, PRIVATE ulong *cost) {
    uint k0 = mean_log2(sum, n);
    uint lo = k0 > 0 ? k0 - 1 : 0u;
    uint hi = min(k0 + 1, MAX_RICE);
    ulong best = INVALID;
    uint best_k = lo;
    for (uint k = lo; k <= hi; k++) {
        ulong c = n * (ulong)(k + 1) + (sum >> k);
        if (c < best) {
            best = c;
            best_k = k;
        }
    }
    *cost = best;
    return best_k;
}

FN uint escape_width(uint magnitude, ulong sum) {
    if (sum == 0) return 0;
    if (magnitude == 0) return 1;
    return 33u - (uint)clz(magnitude);
}

// Estimated partition size for the order choice; must match `partition_estimate` in flac-core's rice.rs:
// Rice estimate minus the average overstatement n(2^k - 1)/2^(k+1) of sum >> k, or the exact escape cost.
FN ulong partition_estimate(ulong n, ulong sum, uint width) {
    ulong rice;
    uint k = estimate_param(sum, n, &rice);
    if (k > 0) rice -= (n * (((ulong)1 << k) - 1)) >> (k + 1);
    if (width <= 31) rice = min(rice, 5 + n * (ulong)width);
    return rice;
}

// Highest usable order up to max_po: divides the block and leaves the first partition non-empty.
FN uint max_usable_order(uint n, uint order, uint max_po) {
    uint po = max_po;
    while (po > 0 && ((n % (1u << po)) != 0 || (n >> po) <= order)) po--;
    return po;
}

// Tree reduction over the work-group: sum of `bits` and maximum of `k`; every work-item must call it and
// receives the results. `red_bits`/`red_k` hold WG entries.
FN ulong reduce(ulong bits, uint k, LOCAL ulong *red_bits, LOCAL uint *red_k, PRIVATE uint *max_k, uint lid) {
    red_bits[lid] = bits;
    red_k[lid] = k;
    BARRIER_LOCAL();
    for (uint stride = WG / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            red_bits[lid] += red_bits[lid + stride];
            red_k[lid] = max(red_k[lid], red_k[lid + stride]);
        }
        BARRIER_LOCAL();
    }
    ulong r = red_bits[0];
    *max_k = red_k[0];
    BARRIER_LOCAL();
    return r;
}

// Sum of `count` values; every work-item must call it.
FN ulong total(LOCAL const ulong *values, uint count, LOCAL ulong *red_bits, LOCAL uint *red_k, uint lid) {
    ulong s = 0;
    for (uint i = lid; i < count; i += WG) s += values[i];
    uint unused;
    return reduce(s, 0, red_bits, red_k, &unused, lid);
}

#define MAX_LEVELS 9

// Exact sums of the finest partition `q` for the parameter `k`: [sum(u >> k), sum(u >> (k+1)), sum(u >> (k+2))]
// via sum(b >> 1) = (sum(b) - sum(b & 1)) / 2 and sum(b >> 2) = (sum(b) - sum(b & 3)) / 4.
FN void store_triple(LOCAL ulong *fine3, uint q, ulong a, uint odd, uint low) {
    fine3[3 * q] = a;
    fine3[3 * q + 1] = (a - odd) >> 1;
    fine3[3 * q + 2] = (a - low) >> 2;
}

// Rice parameter hint of every partition of every order (hints[level(po) + p]); every work-item must call it.
FN void all_hints(uint top, uint n, uint order, LOCAL const ulong *sums, LOCAL uint *hints, uint lid) {
    for (uint i = lid; i < (2u << top) - 1; i += WG) {
        uint po = 31 - clz(i + 1);
        uint p = i + 1 - (1u << po);
        ulong plen = n >> po;
        ulong np = p == 0 ? plen - order : plen;
        ulong cost;
        hints[i] = estimate_param(sums[i], np, &cost);
    }
    BARRIER_LOCAL();
}

// Fills fine3 for order `po` by reading the folded residual once more.
FN void fine_from_memory(uint po, uint top, uint n, uint order, GLOBAL const uint *f, LOCAL const uint *hints,
                         LOCAL ulong *fine3, uint lid) {
    const uint parts = 1u << top;
    const uint flen = n >> top;
    const uint up = top - po;
    for (uint q = lid; q < parts; q += WG) {
        uint h = hints[(1u << po) - 1 + (q >> up)];
        uint k = h > 0 ? h - 1 : 0u;
        uint start = q == 0 ? 0u : q * flen - order;
        uint end = (q + 1) * flen - order;
        ulong a = 0;
        uint odd = 0, low = 0;
        for (uint i = start; i < end; i++) {
            uint base = f[i] >> k;
            a += base;
            odd += base & 1;
            low += base & 3;
        }
        store_triple(fine3, q, a, odd, low);
    }
    BARRIER_LOCAL();
}

// Best coding of partition `p` of order `po` from fine3: Rice around its hint or escape. The partition's sums are
// the fine3 entries of its finest partitions at multiples of `step` (1: all of them; the group size: already added
// up in the first). Returns the bits and sets *k to the parameter (ESCAPED for escape coding).
FN ulong partition_cost(uint po, uint top, uint p, ulong np, LOCAL const ulong *sums, LOCAL const uint *mags,
                        uint h, LOCAL const ulong *fine3, uint step, PRIVATE uint *k_out) {
    const uint level = (1u << po) - 1;
    const uint up = top - po;
    ulong acc[3] = {0, 0, 0};
    for (uint q = p << up; q < (p + 1) << up; q += step) {
        acc[0] += fine3[3 * q];
        acc[1] += fine3[3 * q + 1];
        acc[2] += fine3[3 * q + 2];
    }
    uint lo = h > 0 ? h - 1 : 0u;
    uint hi = min(h + 1, MAX_RICE);
    ulong best = INVALID;
    uint best_k = lo;
    for (uint k = lo; k <= hi; k++) {
        ulong bits = np * (ulong)(k + 1) + acc[k - lo];
        if (bits < best) {
            best = bits;
            best_k = k;
        }
    }
    uint width = escape_width(mags[level + p], sums[level + p]);
    if (width <= 31) {
        ulong bits = 5 + np * (ulong)width;
        if (bits < best) {
            best = bits;
            best_k = ESCAPED;
        }
    }
    *k_out = best_k;
    return best;
}

// Exact size at order `po` from fine3 (finest-partition sums for the parameters of order `po`).
// Every work-item must call it; the result is valid in all of them.
FN ulong finish_order(uint po, uint top, uint n, uint order, LOCAL const ulong *sums, LOCAL const uint *mags,
                      LOCAL const uint *hints, LOCAL const ulong *fine3, LOCAL ulong *red_bits, LOCAL uint *red_k,
                      uint lid) {
    const uint count = 1u << po;
    const uint level = count - 1;
    const ulong plen = n >> po;
    ulong my_bits = 0;
    uint my_k = 0;
    for (uint p = lid; p < count; p += WG) {
        ulong np = p == 0 ? plen - order : plen;
        uint k;
        my_bits += partition_cost(po, top, p, np, sums, mags, hints[level + p], fine3, 1, &k);
        if (k != ESCAPED) my_k = max(my_k, k);
    }
    uint max_k;
    ulong data = reduce(my_bits, my_k, red_bits, red_k, &max_k, lid);
    ulong param_bits = max_k <= MAX_RICE_METHOD0 ? 4 : 5;
    return 6 + (ulong)count * param_bits + data;
}

// Cost and parameter of every partition of order `po` from fine3 (sums at multiples of `step`, see
// partition_cost) into costs[node] and ks[node] (0 for escape coding; ks may be the hint array, whose entry is read
// first). Every work-item must call it.
FN void order_costs(uint po, uint top, uint n, uint order, LOCAL const ulong *sums, LOCAL const uint *mags,
                    LOCAL uint *ks, LOCAL const ulong *fine3, uint step, LOCAL ulong *costs, uint lid) {
    const uint count = 1u << po;
    const uint level = count - 1;
    const ulong plen = n >> po;
    for (uint p = lid; p < count; p += WG) {
        ulong np = p == 0 ? plen - order : plen;
        uint k;
        costs[level + p] = partition_cost(po, top, p, np, sums, mags, ks[level + p], fine3, step, &k);
        ks[level + p] = k == ESCAPED ? 0u : k;
    }
}

#ifdef SIMD_WIDTH
FN ulong shuffle_down_u64(ulong v, uint delta) {
    uint lo = SHUFFLE_DOWN_U32((uint)v, delta);
    uint hi = SHUFFLE_DOWN_U32((uint)(v >> 32), delta);
    return ((ulong)hi << 32) | lo;
}
#endif

// Adds the finest-partition sums of fine3 in groups of 2^up, in parallel: afterwards the first finest partition of
// each group holds the group's sums. Every work-item must call it.
FN void sum_groups(uint up, uint parts, LOCAL ulong *fine3, uint lid) {
    for (uint s = 1; s < (1u << up); s <<= 1) {
        for (uint q = lid; q < parts; q += WG) {
            if ((q & (2 * s - 1)) == 0) {
                fine3[3 * q] += fine3[3 * (q + s)];
                fine3[3 * q + 1] += fine3[3 * (q + s) + 1];
                fine3[3 * q + 2] += fine3[3 * (q + s) + 2];
            }
        }
        BARRIER_LOCAL();
    }
}

// Smallest exact size over orders bottom..top from the costs and parameters of order_costs: one tree reduction
// over all orders at once (each order's total and maximum parameter end up in its first node). Every work-item
// must call it; the result is valid in all of them.
FN ulong best_of_orders(uint top, uint bottom, LOCAL ulong *costs, LOCAL uint *ks, uint lid) {
    const uint nodes = (2u << top) - 1;
    for (uint s = 1; s < (1u << top); s <<= 1) {
        for (uint i = lid; i < nodes; i += WG) {
            uint po = 31 - clz(i + 1);
            uint p = i + 1 - (1u << po);
            if ((p & (2 * s - 1)) == 0 && p + s < (1u << po)) {
                costs[i] += costs[i + s];
                ks[i] = max(ks[i], ks[i + s]);
            }
        }
        BARRIER_LOCAL();
    }
    ulong best = INVALID;
    for (uint po = bottom; po <= top; po++) {
        uint first = (1u << po) - 1;
        ulong param_bits = ks[first] <= MAX_RICE_METHOD0 ? 4 : 5;
        best = min(best, 6 + (ulong)(1u << po) * param_bits + costs[first]);
    }
    return best;
}

// Work-group storage, declared by the kernel entry point.
#define EVALUATE_LOCALS                \
    LOCAL int coefs[32];               \
    LOCAL int ok;                      \
    LOCAL ulong sums[LEVELS];          \
    LOCAL uint mags[LEVELS];           \
    LOCAL ulong estimates[LEVELS];     \
    LOCAL uint hints[LEVELS];          \
    LOCAL ulong fine3[3 * MAX_PARTS];  \
    LOCAL ulong red_bits[WG];          \
    LOCAL uint red_k[WG];

#define EVALUATE_LOCAL_ARGS coefs, &ok, sums, mags, estimates, hints, fine3, red_bits, red_k

FN void evaluate_body(GLOBAL_RO int *samples, GLOBAL_RO Job *jobs, GLOBAL_RO short *coef_stream,
                      GLOBAL uint *scratch, GLOBAL ulong *results,
                      uint first_job, uint scratch_stride, uint min_po, uint max_po, uint exact_all,
                      uint lid, uint g,
                      LOCAL int *coefs, LOCAL int *ok, LOCAL ulong *sums, LOCAL uint *mags,
                      LOCAL ulong *estimates, LOCAL uint *hints, LOCAL ulong *fine3,
                      LOCAL ulong *red_bits, LOCAL uint *red_k) {
    GLOBAL_RO Job *job = &jobs[first_job + g];
    const uint n = job->n;
    const uint order = job->packed & 0xFFu;
    const uint shift = (job->packed >> 8) & 0xFFu;
    const uint narrow = (job->packed >> 16) & 1u;
    GLOBAL_RO int *x = samples + job->offset;
    GLOBAL uint *f = scratch + (ulong)g * scratch_stride;

    if (lid < 32) coefs[lid] = lid < order ? (int)coef_stream[job->coef_start + lid] : 0;
    if (lid == 0) *ok = 1;
    BARRIER_LOCAL();

    // Residual, overflow check and zigzag fold.
    const uint m = n - order;
    if (narrow) {
        // Every partial sum and the residual provably fit 32 bits.
        for (uint t = lid; t < m; t += WG) {
            int sum = 0;
            for (uint j = 0; j < order; j++) sum += coefs[j] * x[t + order - 1 - j];
            int r = x[t + order] - (sum >> shift);
            f[t] = ((uint)r << 1) ^ (uint)(r >> 31);
        }
    } else {
        int bad = 0;
        for (uint t = lid; t < m; t += WG) {
            long sum = 0;
            for (uint j = 0; j < order; j++) sum += (long)coefs[j] * (long)x[t + order - 1 - j];
            long r = (long)x[t + order] - (sum >> shift);
            bad |= r != (long)(int)r;
            int ri = (int)r;
            f[t] = ((uint)ri << 1) ^ (uint)(ri >> 31);
        }
        if (bad) *ok = 0;
    }
    BARRIER_ALL();
    if (!*ok) {
        if (lid == 0) results[first_job + g] = INVALID;
        return;
    }

    // Statistics of the finest usable partition order, then every coarser order.
    const uint top = max_usable_order(n, order, max_po);
    const uint bottom = min(min_po, top);
    const uint parts = 1u << top;
    const uint flen = n >> top;
    for (uint q = lid; q < parts; q += WG) {
        uint start = q == 0 ? 0u : q * flen - order;
        uint end = (q + 1) * flen - order;
        ulong s = 0;
        uint mg = 0;
        for (uint i = start; i < end; i++) {
            uint u = f[i];
            s += u;
            mg |= u >> 1;
        }
        sums[parts - 1 + q] = s;
        mags[parts - 1 + q] = mg;
    }
    BARRIER_LOCAL();
    for (int po = (int)top - 1; po >= 0; po--) {
        uint count = 1u << po;
        uint dst = count - 1;
        uint src = (2u << po) - 1;
        for (uint p = lid; p < count; p += WG) {
            sums[dst + p] = sums[src + 2 * p] + sums[src + 2 * p + 1];
            mags[dst + p] = mags[src + 2 * p] | mags[src + 2 * p + 1];
        }
        BARRIER_LOCAL();
    }

    all_hints(top, n, order, sums, hints, lid);
    ulong best;
    if (!exact_all) {
        // The order with the best estimate (ties: lower order) is coded exactly.
        for (uint i = lid; i < (2u << top) - 1; i += WG) {
            uint po = 31 - clz(i + 1);
            uint p = i + 1 - (1u << po);
            ulong plen = n >> po;
            ulong np = p == 0 ? plen - order : plen;
            estimates[i] = 4 + partition_estimate(np, sums[i], escape_width(mags[i], sums[i]));
        }
        BARRIER_LOCAL();
        ulong best_estimate = INVALID;
        uint best_po = top;
        for (int po = (int)top; po >= (int)bottom; po--) {
            ulong estimate = total(estimates + ((1u << po) - 1), 1u << po, red_bits, red_k, lid);
            if (estimate <= best_estimate) {
                best_estimate = estimate;
                best_po = (uint)po;
            }
        }
        fine_from_memory(best_po, top, n, order, f, hints, fine3, lid);
        best = finish_order(best_po, top, n, order, sums, mags, hints, fine3, red_bits, red_k, lid);
    } else {
        best = INVALID;
#if WG >= MAX_PARTS
        // One pass over the residual: each work-item sums its finest partition for the parameters of every
        // order at once (registers), then each order is finished from local memory.
        const uint levels = top - bottom + 1;
        ulong a[MAX_LEVELS];
        uint odd[MAX_LEVELS], low[MAX_LEVELS], k[MAX_LEVELS];
        for (uint l = 0; l < MAX_LEVELS; l++) {
            a[l] = 0;
            odd[l] = 0;
            low[l] = 0;
            k[l] = 0;
        }
        const uint q = lid;
        if (q < parts) {
            for (uint l = 0; l < levels; l++) {
                uint po = top - l;
                uint h = hints[(1u << po) - 1 + (q >> l)];
                k[l] = h > 0 ? h - 1 : 0u;
            }
            uint start = q == 0 ? 0u : q * flen - order;
            uint end = (q + 1) * flen - order;
            for (uint i = start; i < end; i++) {
                uint u = f[i];
                for (uint l = 0; l < MAX_LEVELS; l++) {
                    if (l < levels) {
                        uint base = u >> k[l];
                        a[l] += base;
                        odd[l] += base & 1;
                        low[l] += base & 3;
                    }
                }
            }
        }
        // Per order: partition costs into `estimates` (unused in this mode) and parameters over the hints.
        for (uint l = 0; l < levels; l++) {
#ifdef SIMD_WIDTH
            // Groups of up to SIMD_WIDTH finest partitions are added up in registers; larger groups keep one sum
            // per SIMD group. a - odd and a - low stay divisible by 2 and 4, so the sums may be added first.
            const uint group = min(1u << l, (uint)SIMD_WIDTH);
            ulong ga = a[l];
            uint godd = odd[l], glow = low[l];
            for (uint s = 1; s < group; s <<= 1) {
                ga += shuffle_down_u64(ga, s);
                godd += SHUFFLE_DOWN_U32(godd, s);
                glow += SHUFFLE_DOWN_U32(glow, s);
            }
            if (q < parts && (q & (group - 1)) == 0) store_triple(fine3, q, ga, godd, glow);
            BARRIER_LOCAL();
            order_costs(top - l, top, n, order, sums, mags, hints, fine3, group, estimates, lid);
#else
            if (q < parts) store_triple(fine3, q, a[l], odd[l], low[l]);
            BARRIER_LOCAL();
            sum_groups(l, parts, fine3, lid);
            order_costs(top - l, top, n, order, sums, mags, hints, fine3, 1u << l, estimates, lid);
#endif
            BARRIER_LOCAL();
        }
        best = best_of_orders(top, bottom, estimates, hints, lid);
#else
        for (int po = (int)top; po >= (int)bottom; po--) {
            fine_from_memory((uint)po, top, n, order, f, hints, fine3, lid);
            ulong bits = finish_order((uint)po, top, n, order, sums, mags, hints, fine3, red_bits, red_k, lid);
            if (bits <= best) best = bits;
        }
#endif
    }
    if (lid == 0) results[first_job + g] = best;
}
