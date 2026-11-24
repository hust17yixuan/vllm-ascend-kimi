"""Configure the 232 pure-decode MegaKDA service from its validated C8 launch template."""

import argparse
import importlib.util
import json
import os
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent
RUNTIME = BASELINE.parent
SOURCE = ROOT / "source"
EXPECTED_TREE = "e75ff71eb68bcab57525ec8464be310d62d5bcc9"
SCHEME = "dp8_tp1_localtp8"
API_PORT, RPC_PORT, KV_PORT = 21302, 22302, 40302


def configure(experts, kv_gib, utilization):
    template = RUNTIME / "launches/launch-c8-pr23015.py"
    spec = importlib.util.spec_from_file_location("c8_launch", template)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    prior.SOURCE = SOURCE
    prior.HEAD = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    tree = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD^{tree}"], text=True).strip()
    if tree != EXPECTED_TREE:
        raise ValueError(f"Unexpected MegaKDA source tree {tree}")
    prior.MODEL = str((BASELINE if experts == 112 else ROOT) / f"K3_1-Pro_W4A8_MXFP_E{experts}")
    reduction = json.loads((Path(prior.MODEL) / "reduction.json").read_bytes())
    assert (reduction["routed_experts"], reduction["layers"], reduction["top_k"]) == (
        experts,
        93,
        16,
    )
    prior.NODES = (232,)
    original = "dp64_tp1_localtp8"
    prior.SCHEMES[original].update(dp=8, tp=1, dp_local=8, api_port=API_PORT, rpc_port=RPC_PORT, kv_port=KV_PORT)
    record = prior.configuration(
        original,
        232,
        max_num_seqs=4,
        max_model_len=132096,
        simulated_kv=True,
        profile_dir=ROOT / "runs" / SCHEME / "profiling",
        max_num_batched_tokens=128,
        hccl_buffsize=512,
    )
    extra = record["additional_config"]
    fine = extra["finegrained_tp_config"]
    for name in ("oproj", "gproj", "qkv_iproj"):
        fine[name + "_tensor_parallel_size"] = 1
    assert all(fine[name + "_tensor_parallel_size"] == 8 for name in ("shared_expert", "lmhead", "embedding", "mlp"))
    package = os.environ["MEGA_KDA_PACKAGE_DIR"]
    vendor = str(Path(package) / "fla_npu/opp/vendors/fla_npu_transformer")
    opp = os.environ["ASCEND_CUSTOM_OPP_PATH"]
    if vendor not in opp.split(":"):
        raise ValueError("Source mega-kda-env.sh before launching the decode worker")
    extra["kda_backend_config"] = {
        "backend": "mega_recurrent_kda_mx",
        "operator_package_dir": package,
    }
    extra["gdn_internal_prefill_checkpoints"] = False
    command = record["command"]
    for flag, value in (
        ("--additional-config", json.dumps(extra)),
        ("--data-parallel-address", "172.27.15.232"),
        ("--kv-cache-memory-bytes", str(int(kv_gib * 1024**3))),
        ("--gpu-memory-utilization", str(utilization)),
    ):
        command[command.index(flag) + 1] = value
    command.remove("--use-replayssm")
    command.remove("--data-parallel-hybrid-lb")
    i = command.index("--data-parallel-start-rank")
    del command[i : i + 2]
    record.update(
        scheme=SCHEME,
        ep_size=8,
        recover_ssm=False,
        source_dir=str(SOURCE),
        main_checkpoint=prior.MODEL,
        ascend_custom_opp_path=opp,
    )
    assert record["global_sequence_slots"] == 32
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", type=int, choices=(16, 112, 116), default=116)
    parser.add_argument("--kv-gib", type=float, default=18)
    parser.add_argument("--utilization", type=float, default=0.88)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    if args.kv_gib <= 0 or not 0 < args.utilization <= 1:
        parser.error("Specify a positive KV budget and utilization in (0, 1]")
    record = configure(args.experts, args.kv_gib, args.utilization)
    if args.print_config:
        print(json.dumps(record, indent=2))
        return
    for port in (API_PORT, RPC_PORT, KV_PORT):
        with socket.socket() as sock:
            sock.bind(("", port))
    for key in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
        "TORCH_DEVICE_BACKEND_AUTOLOAD",
        "PROMETHEUS_MULTIPROC_DIR",
        "VLLM_PP_LAYER_PARTITION",
    ):
        os.environ.pop(key, None)
    os.environ.update(record["environment"])
    os.environ["PYTHONPATH"] = f"{RUNTIME}/launches:{SOURCE}:" + os.environ.get("PYTHONPATH", "")
    run = ROOT / "runs" / SCHEME
    (run / "profiling").mkdir(parents=True, exist_ok=True)
    (run / "launch.json").write_text(json.dumps(record, indent=2))
    os.chdir(SOURCE)
    command = record["command"]
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
