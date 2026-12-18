#include <metal_stdlib>
using namespace metal;

// Phase 0–2 probes and microbenchmarks.
//
// Every kernel takes the same 16-byte uniform so a patched archive still
// matches the pipeline that agx-bench builds. `count` is the number of
// threads that have real work. The host rounds the grid up to a full
// threadgroup; threads at tid >= count return before touching memory.
//
// Compile with fast math off (agx-bench sets MTLCompileOptions.fastMathEnabled
// = false). That keeps the `1.0f` in probe_add_const as an add of a constant,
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
