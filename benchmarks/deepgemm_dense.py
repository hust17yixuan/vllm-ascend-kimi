# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 dense MXFP8 comparison, including quantization and scale packing.

Run from an installed vllm-ascend checkout. JIT warmup is excluded. This is an
operator benchmark; serving TTFT and model accuracy require separate runs.
"""

import argparse
import json
import statistics
from importlib import import_module
from time import perf_counter

import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.deepgemm import DeepGemmMXFP8


def measure_us(fn, warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    device_times, wall_times = [], []
    # Synchronize each sample to include host submission/JIT-adapter overhead
    # in wall_us, alongside device time. Never time the first compilation.
    for _ in range(repeats):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        before = perf_counter()
        start.record()
        fn()
        end.record()
        end.synchronize()
        wall_times.append((perf_counter() - before) * 1e6)
        device_times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(device_times), statistics.median(wall_times)


def run_case(m: int, n: int, k: int, scale_alg: int, warmup: int, repeats: int) -> dict:
    x = torch.randn(m, k, device="npu", dtype=torch.bfloat16)
    raw_weight = torch.randn(n, k, device="npu", dtype=torch.bfloat16)
    w, sw = torch_npu.npu_dynamic_mx_quant(raw_weight, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg)
    weight_nd = w.T.contiguous()
    scale_nd = sw.transpose(0, 1).contiguous()
    weight_nz = torch_npu.npu_format_cast(weight_nd, 29, customize_dtype=torch.float8_e4m3fn)
    weight_gmm = torch_npu.npu_format_cast(weight_nd.unsqueeze(0), 29, customize_dtype=torch.float8_e4m3fn)
    backend = DeepGemmMXFP8.load()

    def quantize():
        return torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg)

    def native(weight):
        qx, sx = quantize()
        return torch_npu.npu_quant_matmul(
            qx,
            weight,
            scale_nd,
            pertoken_scale=sx,
            output_dtype=torch.bfloat16,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )

    def native_gmm(inputs=None):
        qx, sx = quantize() if inputs is None else inputs
        return torch_npu.npu_grouped_matmul(
            x=[qx],
            weight=[weight_gmm],
            scale=[scale_nd.unsqueeze(0)],
            per_token_scale=[sx],
            group_list=torch.full((1,), m, dtype=torch.int64, device=x.device),
            split_item=2,
            group_type=0,
            output_dtype=torch.bfloat16,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]

    def candidate(inputs=None):
        qx, sx = quantize() if inputs is None else inputs
        result = backend.try_apply(qx, sx, weight_nd, scale_nd, torch.bfloat16)
        if result is None:
            raise RuntimeError("Benchmark shape unexpectedly fell back")
        return result

    # Fused RMSNorm/quantization and PreparedLinearInput callers already own
    # the quantized activation. Time that contract separately.
    prepared = quantize()
    paths = {
        "native_nz_qmm": lambda: native(weight_nz),
        "native_nz_gmm": native_gmm,
        "native_nd_qmm": lambda: native(weight_nd),
        "deepgemm_adapter": candidate,
        "native_nz_gmm_prepared": lambda: native_gmm(prepared),
        "deepgemm_prepared": lambda: candidate(prepared),
    }
    reference = paths["native_nz_qmm"]().float()
    results = {}
    for name, fn in paths.items():
        actual = fn().float().reshape_as(reference)
        error = ((actual - reference).square().mean() / reference.square().mean().clamp_min(1e-12)).sqrt().item()
        if not error < 0.01:
            raise AssertionError(f"{name}: normalized RMSE {error} >= 0.01")
        device_us, wall_us = measure_us(fn, warmup, repeats)
        results[name] = {"device_us": device_us, "wall_us": wall_us, "normalized_rmse": error}
    return {"m": m, "n": n, "k": k, "scale_alg": scale_alg, "paths": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1792, 2048, 4096, 8192, 14336, 16384])
    parser.add_argument("--scale-alg", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--num-cores", type=int, help="DeepGEMM AIC count; defaults to the device's Cube core count")
    args = parser.parse_args()
    if min(args.tokens) <= 0 or args.warmup < 1 or args.repeats < 1:
        parser.error("tokens, warmup and repeats must be positive")
    if not is_950():
        raise RuntimeError("This benchmark requires Ascend 950")
    # DeepJIT queries the current ACL device. Initialize it before querying
    # the limit; torch's generic multiprocessor count can refer to AIV cores.
    torch.npu.set_device(0)
    deep_gemm = import_module("deep_gemm")
    default_cores = deep_gemm.get_num_sms()
    if args.num_cores is not None:
        if not 1 <= args.num_cores <= default_cores:
            parser.error(f"num-cores must be between 1 and {default_cores}")
        deep_gemm.set_num_sms(args.num_cores)
    print(
        json.dumps(
            {
                "kind": "device",
                "properties": str(torch.npu.get_device_properties(0)),
                "default_cube_cores": default_cores,
                "deepgemm_cores": deep_gemm.get_num_sms(),
            }
        ),
        flush=True,
    )
    torch.manual_seed(0)
    for n, k in ((4608, 7168), (2112, 7168), (3584, 7168), (7168, 3584)):
        for m in args.tokens:
            print(json.dumps(run_case(m, n, k, args.scale_alg, args.warmup, args.repeats)), flush=True)


if __name__ == "__main__":
    main()
