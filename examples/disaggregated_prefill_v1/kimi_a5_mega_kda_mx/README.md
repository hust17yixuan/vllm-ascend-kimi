# A5-232 MegaKDA MX decode

This deployment runs on the prepared E112/C8 baseline container, with the same vLLM build and native vLLM-Ascend extensions. The source baseline is `fd82c5175eb2d470bae137b10777034faafb8aa2`. The A5 wheel is built from `bf57ff79` and the upstream Python integration is [PR #23002](https://github.com/vllm-project/vllm-ascend/pull/23002).

Inside the container, load its CANN environment and install the wheel in the shared package directory. The launcher sources `mega-kda-env.sh` on each invocation. The Python integration opens the shared wheel's launcher and op-api library by absolute path.

```bash
pkg=/mnt/share/m00938124/mega-kda-mx-install/20261124-bf57ff79
PYTHON_BIN=python3 bash "$pkg/install-wheel.sh" /mnt/share/z00955625/mega-kda-mx/20261124-bf57ff79
```

Place the launch files in the baseline's `single232_e112/mega_mx23002` directory. Its `source` subdirectory must be an isolated baseline checkout with the container's existing native extensions linked in the same way as the original C8 checkout. Run `bash prepare_runtime.sh /absolute/path/to/source` there or use the already prepared checkout on 232. The script verifies the combined source tree before committing it. The other launch dependency is the validated template at `../../launches/launch-c8-pr23015.py`.

```bash
bash start_232_mega.sh --experts 116 --kv-gib 18 --utilization 0.88 --print-config
bash start_232_mega.sh --experts 116 --kv-gib 18 --utilization 0.88
```

The default is 93 layers, 116 routed experts, DP8/TP1/EP8 on 232, and four decode requests per rank. E112 uses the original reduced checkpoint one level up. E16 and E116 use their separately prepared checkpoint directories next to the launch files. QKV, gate, and output projection TP sizes are 1. Shared experts, LM head, embeddings, and dense MLP TP sizes are 8. The D service uses the simulated-KV consumer, Model Runner V2, C8 DSpark, and `FULL_DECODE_ONLY`. Both ReplaySSM and internal GDN prefill checkpoints are disabled.

The E112 attempt and the E116 attempt on a 91.75 GiB usable NPU both reached model initialization and ran out of memory while creating weights. E116 used an 18 GiB explicit KV budget and utilization 0.88. The E116 launch command reproduces that configuration. A successful operator registration or a printed launch plan alone does not validate device execution or service readiness.
