#include <metal_stdlib>
using namespace metal;

// Phase 0–2 probes and microbenchmarks.
//
// Every kernel takes the same 16-byte uniform so a patched archive still
// matches the pipeline that agx-bench builds. `count` is the number of
// threads that have real work. The host rounds the grid up to a full
// threadgroup; threads at tid >= count return before touching memory.
//
// Compile with MTLMathMode.safe (agx-bench sets that on MTLCompileOptions).
// That keeps the `1.0f` in probe_add_const as an add of a constant,
// which is the byte Phase 1 wants to find by diffing __TEXT,__text.

struct DispatchParams {
    uint count;
    uint rows;
    uint cols;
    float scale;
};

// Baseline. Diff this against probe_add_const. The interesting bytes are the
// ones the add, the loads, and the store insert.
kernel void probe_noop(
    constant DispatchParams& params [[buffer(0)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.count) {
        return;
    }
}

// out[tid] = in[tid] + 1.0f
// The literal is the patch target. A sibling shader that adds 2.0f should
// flip the immediate and leave the opcode in place. Confirm on device with
// `run --archive ... --verify --expect-add 2`. The default expectation is +1.
kernel void probe_add_const(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DispatchParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.count) {
        return;
    }
    out[tid] = in[tid] + 1.0f;
}

// STREAM-style triad: two loads, one add, one store.
// bytes = 3 * count * 4.  flops = count.
kernel void vec_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant DispatchParams& params [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.count) {
        return;
    }
    c[tid] = a[tid] + b[tid];
}

// Four independent FP32 FMA chains, 64 iterations.
// Inner-loop work is 4 * 64 * 2 = 512 FLOPs/thread. The setup adds and the
// final sum are not counted. 1.25 and 0.125 are exact in binary16/32 so the
// CPU reference can match. 0.0009765625 is 2^-10, also exact.
// Keep these literals in sync with benchmarks/mlx_baseline.py.
kernel void fma_throughput(
    device float* out [[buffer(0)]],
    constant DispatchParams& params [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.count) {
        return;
    }
    float x = float(tid) * 0.0009765625f + params.scale;
    float a0 = x;
    float a1 = x + 1.0f;
    float a2 = x + 2.0f;
    float a3 = x + 3.0f;
    for (int i = 0; i < 64; ++i) {
        a0 = fma(a0, 1.25f, 0.125f);
        a1 = fma(a1, 1.25f, 0.125f);
        a2 = fma(a2, 1.25f, 0.125f);
        a3 = fma(a3, 1.25f, 0.125f);
    }
    out[tid] = (a0 + a1) + (a2 + a3);
}

// 16-byte streaming copy. `count` is the number of float4s, not floats.
// bytes = count * 16 * 2.
kernel void mem_copy(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant DispatchParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.count) {
        return;
    }
    dst[tid] = src[tid];
}

// Decode-shaped GEMV. One thread owns one row and streams K FP16 weights.
// Accumulate in FP32, store FP16. This is the bandwidth-bound core of a
// batch-1 transformer step. See docs/CONCEPTS.md.
// flops = 2 * rows * cols
// bytes = 2 * (rows * cols + cols + rows)
kernel void gemv_fp16(
    device const half* A [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant DispatchParams& params [[buffer(3)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= params.rows) {
        return;
    }
    const uint K = params.cols;
    // 64-bit index: row * K wraps a 32-bit uint once the matrix exceeds 2^32 elements.
    const device half* rowp = A + ulong(row) * ulong(K);
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        acc += float(rowp[k]) * float(x[k]);
    }
    y[row] = half(acc);
}

// -----------------------------------------------------------------------------
// Phase 2: FP16 GEMV Optimization Race (M4 Max / G16)
// -----------------------------------------------------------------------------

// v1: 1 SIMDgroup (32 lanes) per row, coalesced half4 (64-bit) loads along K,
// FP32 accumulation, simd_sum reduction.
// Launch: logicalThreads = rows * 32.
kernel void gemv_fp16_simd(
    device const half* A [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant DispatchParams& params [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint row = tid >> 5;
    const uint lane = tid & 31u;
    if (row >= params.rows) {
        return;
    }
    const uint K = params.cols;
    const uint K4 = K >> 2;
    const device half* rowp = A + ulong(row) * ulong(K);
    const device half4* row4 = (const device half4*)rowp;
    const device half4* x4 = (const device half4*)x;

    float acc = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        acc += dot(float4(row4[k]), float4(x4[k]));
    }
    const uint tailStart = K4 << 2;
    for (uint k = tailStart + lane; k < K; k += 32u) {
        acc += float(rowp[k]) * float(x[k]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = half(acc);
    }
}

// v2: 1 SIMDgroup computes 4 rows in parallel, reusing loaded x half4 values in
// registers across all 4 rows.
// Launch: logicalThreads = ((rows + 3) / 4) * 32.
kernel void gemv_fp16_multirow(
    device const half* A [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant DispatchParams& params [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint base_row = sg * 4u;
    if (base_row >= params.rows) {
        return;
    }
    const uint K = params.cols;
    const uint K4 = K >> 2;
    const ulong K64 = ulong(K);
    const device half4* x4 = (const device half4*)x;

    if ((base_row + 3u) < params.rows) {
        const device half* r0 = A + ulong(base_row) * K64;
        const device half* r1 = r0 + K64;
        const device half* r2 = r0 + 2ul * K64;
        const device half* r3 = r0 + 3ul * K64;
        const device half4* r0_4 = (const device half4*)r0;
        const device half4* r1_4 = (const device half4*)r1;
        const device half4* r2_4 = (const device half4*)r2;
        const device half4* r3_4 = (const device half4*)r3;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (uint k = lane; k < K4; k += 32u) {
            float4 xv = float4(x4[k]);
            acc0 += dot(float4(r0_4[k]), xv);
            acc1 += dot(float4(r1_4[k]), xv);
            acc2 += dot(float4(r2_4[k]), xv);
            acc3 += dot(float4(r3_4[k]), xv);
        }
        const uint tailStart = K4 << 2;
        for (uint k = tailStart + lane; k < K; k += 32u) {
            float xv = float(x[k]);
            acc0 += float(r0[k]) * xv;
            acc1 += float(r1[k]) * xv;
            acc2 += float(r2[k]) * xv;
            acc3 += float(r3[k]) * xv;
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        acc2 = simd_sum(acc2);
        acc3 = simd_sum(acc3);
        if (lane == 0u) {
            y[base_row + 0u] = half(acc0);
            y[base_row + 1u] = half(acc1);
            y[base_row + 2u] = half(acc2);
            y[base_row + 3u] = half(acc3);
        }
    } else {
        for (uint r = base_row; r < params.rows; ++r) {
            const device half* rp = A + ulong(r) * K64;
            const device half4* rp4 = (const device half4*)rp;
            float acc = 0.0f;
            for (uint k = lane; k < K4; k += 32u) {
                acc += dot(float4(rp4[k]), float4(x4[k]));
            }
            const uint tailStart = K4 << 2;
            for (uint k = tailStart + lane; k < K; k += 32u) {
                acc += float(rp[k]) * float(x[k]);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                y[r] = half(acc);
            }
        }
    }
}

// v3: 1 SIMDgroup per row, 4x unrolled coalesced half4 (64-bit) loads along K
// (4 independent 256-byte SIMDgroup loads per iteration, 1 scalar FP32
// accumulator to keep register pressure low and G16 occupancy maximal).
// Launch: logicalThreads = rows * 32.
kernel void gemv_fp16_tuned(
    device const half* A [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant DispatchParams& params [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint row = tid >> 5;
    const uint lane = tid & 31u;
    if (row >= params.rows) {
        return;
    }
    const uint K = params.cols;
    const uint K4 = K >> 2;
    const device half* rowp = A + ulong(row) * ulong(K);
    const device half4* row4 = (const device half4*)rowp;
    const device half4* x4 = (const device half4*)x;

    float acc = 0.0f;
    uint k = lane;
    for (; k + 96u < K4; k += 128u) {
        half4 w0 = row4[k];
        half4 w1 = row4[k + 32u];
        half4 w2 = row4[k + 64u];
        half4 w3 = row4[k + 96u];
        half4 x0 = x4[k];
        half4 x1 = x4[k + 32u];
        half4 x2 = x4[k + 64u];
        half4 x3 = x4[k + 96u];
        acc += dot(float4(w0), float4(x0))
             + dot(float4(w1), float4(x1))
             + dot(float4(w2), float4(x2))
             + dot(float4(w3), float4(x3));
    }
    for (; k < K4; k += 32u) {
        acc += dot(float4(row4[k]), float4(x4[k]));
    }
    const uint tailStart = K4 << 2;
    if (tailStart < K) {
        for (uint t = tailStart + lane; t < K; t += 32u) {
            acc += float(rowp[t]) * float(x[t]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = half(acc);
    }
}

