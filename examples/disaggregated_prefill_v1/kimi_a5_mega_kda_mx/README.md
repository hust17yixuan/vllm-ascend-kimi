# A5-232 full MegaRecurrentKda decode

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

The default is 93 layers, 116 routed experts, DP8/TP1/EP8 on 232, and four decode requests per rank. E112 uses the original reduced checkpoint one level up. E16 and E116 use their separately prepared checkpoint directories next to the launch files. QKV, gate, and output projection TP sizes are 1. Shared experts, LM head, embeddings, and dense MLP TP sizes are 8. The D service uses the simulated-KV consumer, Model Runner V2, C8 DSpark, and `FULL_DECODE_ONLY`. ReplaySSM is enabled. Internal GDN prefill checkpoints are disabled. Pure speculative decode uses the full hidden-to-output operator. Mixed/prefill and ordinary non-speculative calls use native attention.

The E112 attempt and both E116 attempts on a 91.75 GiB usable NPU ran out of memory during weight construction. E116 was tested with explicit KV budgets of 18 GiB and 10 GiB at utilization 0.88. E16 loaded 78.65 GiB of model weights, then ran out of memory allocating KV in both trials. The 10 GiB per-rank plan reported 135,572 tokens of cache capacity for a 132,096-token request length.

The dbd51b5a wheel exposes both a projected MX path and the full BF16 `MegaRecurrentKda`. The default selects `mega_recurrent_kda` and calls the V2 device metadata interface. Input projection, convolution, recurrence, gated normalization and output projection are inside the same device kernel. The loader expands E4M3FN QKV weights with their group-32 E8M0 scales once per layer. The service adapter maps paged convolution/checkpoint slots to request-indexed replay records. It accepts graph padding and reordered requests. This adds a persistent BF16 copy of QKV (504 MiB for a 96-head layer) alongside the native fallback weights.

On A5-232, 4 requests per rank with 8 verifier positions per request gave median rank-0 device spans across five replays of 396.367 us (native ReplaySSM, ordinary projections), 295.243 us (native ReplaySSM, sharded QKV/gate/O on eight NPUs including collectives), and 534.647 us (full kernel with operands prepared). The full vLLM layer entry with paged state adaptation took 679.794 us. These are single-layer results. Full-service readiness and end-to-end TPOT on this BF16 path are unverified.
