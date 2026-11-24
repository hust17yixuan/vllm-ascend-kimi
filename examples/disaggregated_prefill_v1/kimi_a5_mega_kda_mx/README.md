# A5-232 MegaKDA MX decode

This deployment runs on the prepared E112/C8 baseline container, with the same vLLM build and native vLLM-Ascend extensions. The source baseline is `fd82c5175eb2d470bae137b10777034faafb8aa2`. The A5 wheel is built from `dbd51b5a` and the upstream Python integration is [PR #23002](https://github.com/vllm-project/vllm-ascend/pull/23002).

Inside the container, load its CANN environment and install the wheel in the shared package directory. The launcher sources `mega-kda-env.sh` on each invocation. The Python integration opens the shared wheel's launcher and op-api library by absolute path.

```bash
pkg=/mnt/share/m00938124/mega-kda-mx-install/20261124-dbd51b5a
PYTHON_BIN=python3 bash "$pkg/install-wheel.sh" /mnt/share/z00955625/mega-kda-mx/20261124-dbd51b5a
```

Place the launch files in the baseline's `single232_e112/mega_mx23002` directory. Its `source` subdirectory must be an isolated baseline checkout with the container's existing native extensions linked in the same way as the original C8 checkout. Run `bash prepare_runtime.sh /absolute/path/to/source` there or use the already prepared checkout on 232. The script verifies the combined source tree before committing it. The other launch dependency is the validated template at `../../launches/launch-c8-pr23015.py`.

```bash
bash start_232_mega.sh --experts 116 --kv-gib 10 --utilization 0.88 --print-config
bash start_232_mega.sh --experts 116 --kv-gib 10 --utilization 0.88
```

The default is 93 layers, 116 routed experts, DP8/TP1/EP8 on 232, and four decode requests per rank. E112 uses the original reduced checkpoint one level up. E16 and E116 use their separately prepared checkpoint directories next to the launch files. QKV, gate, and output projection TP sizes are 1. Shared experts, LM head, embeddings, and dense MLP TP sizes are 8. The D service uses the simulated-KV consumer, Model Runner V2, C8 DSpark, and `FULL_DECODE_ONLY`. Both ReplaySSM and internal GDN prefill checkpoints are disabled.

The E112 attempt and both E116 attempts on a 91.75 GiB usable NPU ran out of memory during weight construction. E116 was tested with explicit KV budgets of 18 GiB and 10 GiB at utilization 0.88. E16 loaded 78.65 GiB of model weights, then ran out of memory allocating KV in both trials. The 10 GiB per-rank plan reported 135,572 tokens of cache capacity for a 132,096-token request length.

On the ordinary projection path with real layer-1 weights, the dbd51b5a wheel completed a one-card decode-layer graph replay on A5-232. Four requests with eight verifier positions each gave median device times of 461.398 us for native and 626.925 us for Mega. At eight requests the medians were 591.177 and 884.479 us. Both runs used 31 replays per backend and matched synthetic nonzero state. These timings cover the attention sublayer through the output projection. End-to-end service TPOT for this wheel is unmeasured.
