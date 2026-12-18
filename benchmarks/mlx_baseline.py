#!/usr/bin/env python3
"""MLX counterparts of the agx-bench kernels.

Times are host intervals around ``mx.eval``, not ``MTLCommandBuffer`` GPU
timestamps. Read them next to agx-bench on the same shapes. A small problem
is mostly launch overhead on both sides.

``fma_throughput`` is a ``mx.fast.metal_kernel`` with the same 4x64 FP32 FMA
loop as ``Shaders/kernels.metal``. ``vec_add`` and ``gemv_fp16`` use the same
API so the three numbers come from one launch path. The default scale is
0.5, matching agx-bench.

Requires Apple Silicon and ``pip install mlx``. If mlx is missing this exits
0 and says so, so ``scripts/run_phase0.sh`` can keep going.
"""

from __future__ import annotations

import argparse
import sys
import time


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MLX baselines for agx-bench kernels")
    parser.add_argument("--elements", type=int, default=1 << 22)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--kernel", default="all", choices=("all", "vec_add", "fma_throughput", "gemv_fp16"))
    args = parser.parse_args(argv)
    if args.elements <= 0 or args.rows <= 0 or args.cols <= 0 or args.iters <= 0 or args.warmup < 0:
        print("error: sizes and iters must be positive", file=sys.stderr)
        return 2

    try:
        import mlx.core as mx
    except ImportError:
        print("mlx is not installed; skipping the MLX baseline.")
        print("On the Mac: pip install mlx")
        return 0

    print(f"device: {mx.default_device()}")
    print("timer: host time around mx.eval (not gpuStartTime)")
    print(f"warmup: {args.warmup}")
    print(f"iters: {args.iters}")
    print("rates: median (p50) host interval")
    print()

    names = ["vec_add", "fma_throughput", "gemv_fp16"] if args.kernel == "all" else [args.kernel]
    rows = []
    try:
        for name in names:
            rows.append(run_one(mx, name, args))
    except Exception as exc:  # mlx raises if this machine has no Metal GPU
        print(f"error: MLX baseline failed: {exc}", file=sys.stderr)
        return 1

    print("| kernel | min ms | p50 ms | p95 ms | mean ms | GB/s | GFLOP/s | TFLOP/s |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['name']} | {row['min']:.4f} | {row['p50']:.4f} | "
            f"{row['p95']:.4f} | {row['mean']:.4f} | {row['gbps']} | "
            f"{row['gflops']} | {row['tflops']} |"
        )
    print()
    return 0


def run_one(mx, name: str, args) -> dict[str, object]:
    if name == "vec_add":
        samples, nbytes, flops = time_vec_add(mx, args.elements, args.warmup, args.iters)
        formula = "bytes = 3 * elements * 4; flops = elements"
    elif name == "fma_throughput":
        samples, nbytes, flops = time_fma(mx, args.elements, args.scale, args.warmup, args.iters)
        formula = "flops = elements * 4 * 64 * 2; bytes = elements * 4"
    elif name == "gemv_fp16":
        samples, nbytes, flops = time_gemv(mx, args.rows, args.cols, args.warmup, args.iters)
        formula = "flops = 2 * rows * cols; bytes = 2 * (rows * cols + cols + rows)"
    else:
        raise SystemExit(f"unknown kernel {name}")
    dist = summarize(samples)
    print(f"kernel: {name}")
    print(f"formula: {formula}")
    print(
        f"ms min/p50/p95/mean: {dist['min']:.4f} / {dist['p50']:.4f} / "
        f"{dist['p95']:.4f} / {dist['mean']:.4f}"
    )
    gbps = bandwidth(nbytes, dist["p50"])
    gflops = bandwidth(flops, dist["p50"])
    print(f"GB/s (p50): {gbps}")
    print(f"GFLOP/s (p50): {gflops}")
    print(f"TFLOP/s (p50): {tflops(flops, dist['p50'])}")
    print()
    return {
        "name": name,
        "min": dist["min"],
        "p50": dist["p50"],
        "p95": dist["p95"],
        "mean": dist["mean"],
        "gbps": gbps,
        "gflops": gflops,
        "tflops": tflops(flops, dist["p50"]),
    }


def time_vec_add(mx, n: int, warmup: int, iters: int) -> tuple[list[float], int, int]:
    a = mx.arange(n, dtype=mx.float32)
    b = mx.ones((n,), dtype=mx.float32)
    source = """
        uint tid = thread_position_in_grid.x;
        c[tid] = a[tid] + b[tid];
    """
    kernel = mx.fast.metal_kernel(
        name="agx_vec_add",
        input_names=["a", "b"],
        output_names=["c"],
        source=source,
    )

    def launch():
        return kernel(
            inputs=[a, b],
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
            grid=(n, 1, 1),
            threadgroup=(256, 1, 1),
        )[0]

    samples = time_calls(mx, launch, warmup, iters)
    if n <= 4096:
        check = launch()
        host = mx.add(a, b)
        mx.eval(check, host)
        error = float(mx.max(mx.abs(check - host)).item())
        if error != 0.0:
            raise RuntimeError(f"vec_add MLX kernel did not match mx.add (max abs {error})")
    return samples, n * 12, n


def time_fma(mx, n: int, scale: float, warmup: int, iters: int) -> tuple[list[float], int, int]:
    scale_buf = mx.array([scale], dtype=mx.float32)
    # Same literals as Shaders/kernels.metal. 0.0009765625 is 2^-10.
    source = """
        uint tid = thread_position_in_grid.x;
        float x = float(tid) * 0.0009765625f + scale[0];
        float a0 = x;
        float a1 = x + 1.0f;
        float a2 = x + 2.0f;
        float a3 = x + 3.0f;
        for (uint i = 0; i < 64u; ++i) {
            a0 = fma(a0, 1.25f, 0.125f);
            a1 = fma(a1, 1.25f, 0.125f);
            a2 = fma(a2, 1.25f, 0.125f);
            a3 = fma(a3, 1.25f, 0.125f);
        }
        out[tid] = (a0 + a1) + (a2 + a3);
    """
    kernel = mx.fast.metal_kernel(
        name="agx_fma_throughput",
        input_names=["scale"],
        output_names=["out"],
        source=source,
    )

    def launch():
        return kernel(
            inputs=[scale_buf],
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
            grid=(n, 1, 1),
            threadgroup=(256, 1, 1),
        )[0]

    samples = time_calls(mx, launch, warmup, iters)
    return samples, n * 4, n * 4 * 64 * 2


def time_gemv(mx, rows: int, cols: int, warmup: int, iters: int) -> tuple[list[float], int, int]:
    matrix = mx.ones((rows, cols), dtype=mx.float16)
    vector = mx.ones((cols,), dtype=mx.float16)
    source = """
        uint row = thread_position_in_grid.x;
        uint M = A_shape[0];
        uint K = A_shape[1];
        if (row >= M) return;
        float acc = 0.0f;
        ulong base = ulong(row) * ulong(K);
        for (uint k = 0; k < K; ++k) {
            acc += float(A[base + k]) * float(x[k]);
        }
        y[row] = half(acc);
    """
    kernel = mx.fast.metal_kernel(
        name="agx_gemv_fp16",
        input_names=["A", "x"],
        output_names=["y"],
        source=source,
    )

    def launch():
        return kernel(
            inputs=[matrix, vector],
            output_shapes=[(rows,)],
            output_dtypes=[mx.float16],
            grid=(rows, 1, 1),
            threadgroup=(256, 1, 1),
        )[0]

    samples = time_calls(mx, launch, warmup, iters)
    nbytes = 2 * (rows * cols + cols + rows)
    flops = 2 * rows * cols
    return samples, nbytes, flops


def time_calls(mx, launch, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        mx.eval(launch())
    samples: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        mx.eval(launch())
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "min": ordered[0],
        "p50": percentile(ordered, 0.50),
        "p95": percentile(ordered, 0.95),
        "mean": sum(samples) / len(samples),
    }


def percentile(ordered: list[float], p: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = p * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bandwidth(amount: int, ms: float) -> str:
    if amount <= 0 or ms <= 0:
        return "—"
    return f"{amount / (ms / 1000.0) / 1e9:.3f}"


def tflops(flops: int, ms: float) -> str:
    if flops <= 0 or ms <= 0:
        return "—"
    return f"{flops / (ms / 1000.0) / 1e12:.3f}"


if __name__ == "__main__":
    sys.exit(main())
