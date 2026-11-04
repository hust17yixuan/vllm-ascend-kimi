---
render_macros: false
---

# Kimi K3.1 Pro Deployment Guide for Ascend

## 1 Introduction

!!! note "Note"

    The PD separation deployments in this guide demonstrate the basic workflow for running Prefill and Decode separately. They are example/reference designs and are not recommended for direct use in production.

    For production deployment, refer to the [MindIE Motor](https://www.hiascend.com/document/detail/en/mindie/latest/quickstart/docs/en/user_guide/quick_start.md) solution with vLLM-Ascend.

Kimi K3.1 Pro is a multimodal Mixture-of-Experts (MoE) model developed by Moonshot AI as an evolution of Kimi K3. It retains the hybrid attention and Latent MoE architecture and introduces DSA sparse attention. The model supports visual understanding and a one-million-token context, combining language understanding, reasoning, and tool calling for coding, long-document processing, and multi-step agent tasks.

This guide covers feature configuration, environment preparation, multi-node Prefill/Decode (PD) separation, functional verification, and accuracy and performance evaluation for Kimi K3.1 Pro. Deployment scenarios include basic PD separation, 1M long-context PD separation, and pooled PD separation.

This guide provides eight-node 4P4D basic and 1M configurations for A3 and A5. Use the parallelism, cache types, and parsers specified by each platform's templates. See Section 5.3 for pending pooled deployment items.

This guide is based on **vLLM-Ascend 0.30.0**, the first version in which we support Kimi K3.1 Pro inference deployment on Ascend A3 and A5.

## 2 Supported Features

!!! important "Important"

    Kimi K3.1 Pro uses Model Runner V2. Set `VLLM_USE_V2_MODEL_RUNNER=1` on every node before starting the service.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
```

Refer to the [feature guide](../../user_guide/feature_guide/index.md) for feature configuration.

## 3 Prerequisites

### 3.1 Model Weights

| Weight Version | Hardware Requirements | Download Links | Notes |
|---|---|---|---|
| Kimi K3.1 Pro target model (A3)<br><span style="color:#c00000;font-weight:700">[TODO: Weight name and revision]</span> | PD separation:<br>8 Atlas 800I A3 servers, with 16 devices per node (64 GB × 16). | <span style="color:#c00000;font-weight:700">[TODO]</span> | Use the W4A8 quantized checkpoint for A3 with `--quantization ascend`. See Section 5 for the topology and loading options. |
| Kimi K3.1 Pro target model (A5)<br><span style="color:#c00000;font-weight:700">[TODO: Weight name and revision]</span> | PD separation:<br>8 950DT servers, with 8 devices per node. | <span style="color:#c00000;font-weight:700">[TODO]</span> | Use the W4A8_MXFP quantized checkpoint for A5 with `--quantization ascend`. See Section 5 for the topology and loading options. |
| DSpark draft model (A3)<br><span style="color:#c00000;font-weight:700">[TODO: Model name and revision]</span> | Atlas 800I A3 | <span style="color:#c00000;font-weight:700">[TODO]</span> | Used for DSpark speculative decoding. Download a compatible draft model in addition to the target model. |
| DSpark draft model (A5)<br><span style="color:#c00000;font-weight:700">[TODO: Model name and revision]</span> | 950DT products | <span style="color:#c00000;font-weight:700">[TODO]</span> | Used for DSpark speculative decoding. Download a compatible draft model in addition to the target model. |

The target checkpoint directory must contain the model configuration, tokenizer, image processor, and model weight files required by the Kimi K3.1 Pro release. For DSpark speculative decoding in PD separation or pooled PD deployment, select a draft checkpoint from the table above that matches both the platform and the target model.

For each role, `draft_tensor_parallel_size` must match the target model's `--tensor-parallel-size`; Prefill and Decode may use different TP sizes.

**Paths:** Download the target weights and record their absolute directory path. The commands use `<YOUR_MODEL_PATH>` for the target checkpoint and `<YOUR_DRAFT_MODEL_PATH>` for the DSpark draft checkpoint. DSpark3 is optional on A3 and already enabled in the A5 templates, which require both paths. Use the same paths on every node, preferably in a shared directory such as `/root/.cache/` configured as a shared mount, and mount those directories inside every container.

### 3.2 Verify Multi-node Communication

Before multi-node deployment, follow the [multi-node communication verification guide](../../getting_started/installation.md#installation-multi-node) to check communication within and between nodes.

## 4 Installation {#4-installation}

### 4.1 Docker Image Installation

Select an image for the deployment platform and host operating system, and start a container on every node. Refer to the [installation guide](../../getting_started/installation.md) for additional container options.

=== "Ascend A3"

    Select the complete command for the host operating system and run it on every node. If the model directory is outside `/root/.cache/`, update the mount path accordingly.

    === "Ubuntu"

        <span style="color:#c00000;font-weight:700">[TODO: A3 / Ubuntu image URL; replace the IMAGE placeholder below]</span>

        ```bash
        export IMAGE="<KIMI_K31_A3_UBUNTU_IMAGE>"
        docker run --rm \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            --privileged=true \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci8 \
            --device /dev/davinci9 \
            --device /dev/davinci10 \
            --device /dev/davinci11 \
            --device /dev/davinci12 \
            --device /dev/davinci13 \
            --device /dev/davinci14 \
            --device /dev/davinci15 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
            -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
            -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
            -v /etc/ascend_install.info:/etc/ascend_install.info \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

    === "openEuler"

        <span style="color:#c00000;font-weight:700">[TODO: A3 / openEuler image URL; replace the IMAGE placeholder below]</span>

        ```bash
        export IMAGE="<KIMI_K31_A3_OPENEULER_IMAGE>"
        docker run --rm \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            --privileged=true \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci8 \
            --device /dev/davinci9 \
            --device /dev/davinci10 \
            --device /dev/davinci11 \
            --device /dev/davinci12 \
            --device /dev/davinci13 \
            --device /dev/davinci14 \
            --device /dev/davinci15 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
            -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
            -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
            -v /etc/ascend_install.info:/etc/ascend_install.info \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

=== "Ascend A5 (Image Pending)"

    The K3.1 Pro image URLs for A5 are pending. The existing container templates are retained below; select an image that includes `kimi_k3` support and matching dependencies. See Chapter 5 for the service launch configurations.

    === "Ubuntu"

        <span style="color:#c00000;font-weight:700">[TODO: A5 / Ubuntu image URL; replace the IMAGE placeholder below]</span>

        ```bash
        export IMAGE="<KIMI_K31_A5_UBUNTU_IMAGE>"
        docker run --rm \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            --privileged=true \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci_manager \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
            -v /etc/ascend_install.info:/etc/ascend_install.info \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

    === "openEuler"

        <span style="color:#c00000;font-weight:700">[TODO: A5 / openEuler image URL; replace the IMAGE placeholder below]</span>

        ```bash
        export IMAGE="<KIMI_K31_A5_OPENEULER_IMAGE>"
        docker run --rm \
            --name kimi-k31 \
            --shm-size=1g \
            --net=host \
            --privileged=true \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci_manager \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
            -v /etc/ascend_install.info:/etc/ascend_install.info \
            -v /root/.cache:/root/.cache \
            -it "$IMAGE" bash
        ```

After starting the container, check its status with `docker ps`.

### 4.2 Source Code Installation

If you do not use the Docker images above, you can build from source. Follow the [installation guide](../../getting_started/installation.md) to install vLLM-Ascend and prepare the same runtime environment on every deployment node.

Kimi K3.1 Pro model configuration, multimodal processing, reasoning parsing, and tool-call parsing are registered by vLLM-Ascend. Use vLLM and vLLM-Ascend source revisions compatible with **vLLM-Ascend 0.30.0**, the version used in this guide.

## 5 Online Service Deployment {#5-online-service-deployment}

This section covers basic PD separation, 1M long-context PD separation, and pooled PD separation. Enable `VLLM_USE_V2_MODEL_RUNNER=1` on every node, use `kimi-k3.1-pro` as the served model name, and fill in model paths as described in Section 3.1. The A3 and A5 basic and 1M configurations follow their respective deployment scripts; pending pooled configuration items are listed in Section 5.3.

### 5.1 Basic Multi-node PD Separation Deployment {#51-pd-deployment}

!!! note "DCP for Long Contexts"

    **A3:** The basic configuration already enables DCP16 on Decode.

    **A5:** The basic configuration already enables DCP8 on Decode.

    See [Section 5.2](#52-long-context) for long-context and 1M deployment.

#### 5.1.1 Create the Engine Templates

=== "Ascend A3"

    A3 uses eight nodes in a 4P4D deployment: **PP4 / PCP4 / TP4** on Prefill, with layer partition `25,25,24,19`, and **DP4 / DCP16 / TP16** on Decode. Only P0 exposes the Prefill API; each of the four Decode nodes exposes its own API.

    Both roles use Model Runner V2 and MooncakeConnectorV2, with a maximum model length of `204800`. Prefill uses eager execution and a GPU memory utilization setting of `0.90`, enables PCP4, and disables MegaMoE. Decode uses `FULL_DECODE_ONLY` and a GPU memory utilization setting of `0.80`, with shared-expert multistream overlap, scheduler recomputation, and MLAPO enabled. Shared-expert DP is disabled on both roles.

    Leave `HCCL_OP_EXPANSION_MODE` unset on Prefill and set it to `AIV` on Decode. Both roles use `HCCL_BUFFSIZE=1024`. The main attention cache and indexer K cache use INT8, with a block size of `768`; Decode also uses an interleave size of `768`. The Prefill topology in the connector configuration on both roles is TP4 / PCP4 / PP4.

    DSpark3 is optional. Draft TP is 4 on Prefill and 16 on Decode and must match the target TP on each role; both roles use three speculative tokens. Refer to the [Mooncake PD disaggregation guide](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md) for the general service workflow.

    MooncakeConnectorV2 exchanges actual layer metadata through its handshake, so neither role needs `pp_layer_partition` in `kv_connector_extra_config`. Keep `VLLM_PP_LAYER_PARTITION=25,25,24,19` on every Prefill node; leave this environment variable unset on Decode.

    The A3 templates set `enable_flashcomm1` to `false` on Prefill and `true` on Decode; the values do not need to match across roles. This switch controls the generic MoE sequence-parallel path, whose effective behavior also depends on the topology and matching implementation. Kimi K3 also has model-specific sequence-parallel conditions. Check startup logs during deployment rather than inferring runtime behavior from the configured value alone.

    To enable DSpark3, replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of the A3 draft model listed in Section 3.1. Use the same draft checkpoint on both roles and the same directory path on every node.

    === "Prefill"

        Save the Prefill template below as `run_dp_template.sh` on each Prefill node. Fill in the local IP, network interface, and model path. Add `--headless` to the `vllm serve` command on P1–P3. Fill in the KV port and the HCCL base port and port range for your environment (range format: `start-end`), avoiding port conflicts.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        KV_PORT='<PREFILL_KV_PORT>'
        nic_name='<PREFILL_NIC_NAME>'
        local_ip='<PREFILL_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD HCCL_OP_EXPANSION_MODE VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_IF_BASE_PORT='<PREFILL_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<PREFILL_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        # TP4 x PCP4 requires all 16 local devices; the launcher passes only TP devices in $1.
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export OMP_NUM_THREADS=1
        export OMP_PROC_BIND=false
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export VLLM_PP_LAYER_PARTITION="25,25,24,19"
        export FLA_STABLE_DEBUG_DESC=0

        vllm serve '<YOUR_MODEL_PATH>' \
            --host 0.0.0.0 \
            --port "$2" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "$3" \
            --pipeline-parallel-size 4 \
            --prefill-context-parallel-size 4 \
            --decode-context-parallel-size 1 \
            --nnodes 4 \
            --node-rank "$4" \
            --distributed-executor-backend mp \
            --data-parallel-backend mp \
            --master-addr "$5" \
            --master-port "$6" \
            --tensor-parallel-size "$7" \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 204800 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 12 \
            --enforce-eager \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --block-size 768 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --enable-prefix-caching \
            --additional-config '{"enable_flashcomm1":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":0,"enable_shared_expert_dp":false}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config \
            '{
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_producer",
              "kv_port": "'"$KV_PORT"'",
              "kv_connector_extra_config": {
                "prefill": {
                  "dp_size": 1,
                  "tp_size": 4,
                  "pp_size": 4,
                  "pcp_size": 4,
                  "dcp_size": 1
                },
                "decode": {
                  "dp_size": 4,
                  "tp_size": 16,
                  "pp_size": 1,
                  "pcp_size": 1,
                  "dcp_size": 16
                }
              }
            }'
        ```

        **Optional: Enable DSpark3**

        Add the following option to the `vllm serve` command above, retaining a trailing backslash if it is inserted before the last line. Enable it on both roles, using the same draft checkpoint and three speculative tokens.

        ```bash
        --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":4,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":true}'
        ```

    === "Decode"

        Save the Decode template below as `run_dp_template.sh` on each Decode node. Fill in the local IP, network interface, and model path. Fill in the KV port and the HCCL base port and port range for your environment (range format: `start-end`), avoiding port conflicts.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        KV_PORT='<DECODE_KV_PORT>'
        nic_name='<DECODE_NIC_NAME>'
        local_ip='<DECODE_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_IF_BASE_PORT='<DECODE_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<DECODE_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export OMP_NUM_THREADS=1
        export OMP_PROC_BIND=false
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export FLA_STABLE_DEBUG_DESC=0

        vllm serve '<YOUR_MODEL_PATH>' \
            --host 0.0.0.0 \
            --port "$2" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "$3" \
            --data-parallel-size-local 1 \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --distributed-executor-backend mp \
            --tensor-parallel-size "$7" \
            --pipeline-parallel-size 1 \
            --prefill-context-parallel-size 1 \
            --decode-context-parallel-size 16 \
            --cp-kv-cache-interleave-size 768 \
            --block-size 768 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 204800 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 12 \
            --trust-remote-code \
            --gpu-memory-utilization 0.80 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --enable-prefix-caching \
            --additional-config '{"enable_flashcomm1":true,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":false,"enable_mlapo":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config \
            '{
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": "'"$KV_PORT"'",
              "kv_connector_extra_config": {
                "prefill": {
                  "dp_size": 1,
                  "tp_size": 4,
                  "pp_size": 4,
                  "pcp_size": 4,
                  "dcp_size": 1
                },
                "decode": {
                  "dp_size": 4,
                  "tp_size": 16,
                  "pp_size": 1,
                  "pcp_size": 1,
                  "dcp_size": 16
                }
              }
            }'
        ```

        **Optional: Enable DSpark3**

        Add the following option to the `vllm serve` command above, retaining a trailing backslash if it is inserted before the last line. Enable it on both roles, using the same draft checkpoint and three speculative tokens.

        ```bash
        --speculative-config '{"method":"dspark","model":"<YOUR_DRAFT_MODEL_PATH>","num_speculative_tokens":3,"draft_tensor_parallel_size":16,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","enforce_eager":false}'
        ```

=== "Ascend A5"

    A5 uses eight nodes in a 4P4D topology: DP1 / PP4 / PCP8 / TP1 on Prefill, with layer partition `24,24,24,21`, and DP4 / TP8 / DCP8 on Decode. Only P0 exposes a Prefill API; P1–P3 use `--headless`, and all four Decode nodes expose APIs.

    Both roles use `--max-model-len 140000` in the basic configuration. The target model uses W4A8_MXFP weights with `--quantization ascend`; the main attention and indexer K caches use FP8. Both roles enable Model Runner V2 and CCU communication (`HCCL_OP_EXPANSION_MODE=CCU_SCHED`), with `HCCL_BUFFSIZE` set to `2000/800` on Prefill/Decode.

    Prefill uses eager execution, memory utilization `0.90`, a batched-token limit of `16384`, and a sequence limit of `64`, with `enable_flashcomm1=true`, `enable_shared_expert_dp=true`, and MegaMoE disabled. Decode uses `FULL_DECODE_ONLY`, memory utilization `0.92`, a batched-token limit of `768`, and a sequence limit of `64`, with MLAPO, shared-expert multistream overlap, and scheduler recomputation enabled. Both roles use block size and interleave size `768`.

    Prefill retains `enable_flashcomm1=true` in this section. The current TP1 configuration does not meet the TP > 1 requirement for generic MoE sequence parallelism or shared-expert DP, so the configured values do not imply that these paths are active; check startup logs for the matching version. All A5 Decode templates configure MLAPO through `enable_mlapo=true` in `--additional-config`.

    The A5 basic and 1M templates enable DSpark3 with the same draft checkpoint on both roles, draft TP `1/8` on Prefill/Decode matching the target TP on each role, three speculative tokens, draft `enforce_eager=false`, and `kv_cache_dtype=auto`. The Prefill target model retains `--enforce-eager`. Replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of the corresponding draft checkpoint from Section 3.1.

    The templates use `--tokenizer-mode kimi_k3`. For reasoning parsing and tool calling, also configure `--reasoning-parser kimi_k3`, `--tool-call-parser kimi_k3`, and `--enable-auto-tool-choice` together as described in Section 10.

    Fill in a unique `<PREFILL_ENGINE_ID>` or `<DECODE_ENGINE_ID>` for each engine. Use distinct node ranks for P0–P3; the template automatically adds `--headless` on P1–P3.

    === "Prefill"

        Save the Prefill template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        #!/usr/bin/env bash
        set -e

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"
        KV_PORT="<PREFILL_KV_PORT>"
        ENGINE_ID="<PREFILL_ENGINE_ID>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        node_rank="$4"
        master_addr="$5"
        master_port="$6"
        headless_args=()
        if (( node_rank > 0 )); then
            headless_args=(--headless)
        fi

        # TP1 x PCP8 uses all eight local devices; the launcher passes only TP devices in $1.
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=2000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_ASCEND_ENABLE_MLAPO=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_PP_LAYER_PARTITION=24,24,24,21

        vllm serve "<YOUR_MODEL_PATH>" \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --tensor-parallel-size "$7" \
            --prefill-context-parallel-size 8 \
            --nnodes 4 \
            --node-rank "$node_rank" \
            --master-addr "$master_addr" \
            --master-port "$master_port" \
            --pipeline-parallel-size 4 \
            "${headless_args[@]}" \
            --block-size 768 \
            --cp-kv-cache-interleave-size 768 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 140000 \
            --max-num-batched-tokens 16384 \
            --gpu-memory-utilization 0.90 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --enforce-eager \
            --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":0,"enable_force_eplb":false}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_producer",
          "kv_port": "'"$KV_PORT"'",
          "engine_id": "'"$ENGINE_ID"'",
          "kv_connector_extra_config": {
            "prefill": {
              "pp_size": 4,
              "pcp_size": 8,
              "dp_size": 1,
              "tp_size": 1
            },
            "decode": {
              "dp_size": 4,
              "tp_size": 8
            }
          }
        }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

    === "Decode"

        Save the Decode template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        #!/usr/bin/env bash
        set -e

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<DECODE_NIC_NAME>"
        local_ip="<DECODE_LOCAL_IP>"
        KV_PORT="<DECODE_KV_PORT>"
        ENGINE_ID="<DECODE_ENGINE_ID>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1

        vllm serve "<YOUR_MODEL_PATH>" \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --tensor-parallel-size "$7" \
            --decode-context-parallel-size 8 \
            --block-size 768 \
            --cp-kv-cache-interleave-size 768 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 140000 \
            --max-num-batched-tokens 768 \
            --gpu-memory-utilization 0.92 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"recompute_scheduler_enable":true}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_consumer",
          "kv_port": "'"$KV_PORT"'",
          "engine_id": "'"$ENGINE_ID"'",
          "kv_connector_extra_config": {
            "prefill": {
              "pp_size": 4,
              "pcp_size": 8,
              "dp_size": 1,
              "tp_size": 1
            },
            "decode": {
              "dp_size": 4,
              "tp_size": 8
            }
          }
        }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

#### 5.1.2 Start the Engines and Proxy

=== "Ascend A3"

    Deploy `launch_online_dp.py` on every node and save the corresponding Prefill or Decode template as `run_dp_template.sh`. Replace the launch placeholders using the table below and run the command on the corresponding node.

    Template arguments `$1`–`$7` are the device list, API port, DP size, node rank, group master IP, master/RPC port, and TP size. A3 Prefill uses TP4 × PCP4, so its template explicitly exposes all 16 logical NPU devices. Decode uses TP16 and the device list passed by the launcher.

    ```bash
    python launch_online_dp.py \
        --dp-size '<DP_SIZE>' \
        --tp-size '<TP_SIZE>' \
        --dp-size-local 1 \
        --dp-rank-start '<LOCAL_RANK>' \
        --dp-address '<PD_MASTER_IP>' \
        --dp-rpc-port '<DP_RPC_PORT>' \
        --vllm-start-port '<VLLM_START_PORT>'
    ```


    | Placeholder | A3 Prefill | A3 Decode |
    |---|---|---|
    | `<DP_SIZE>` | `1` | `4` |
    | `<TP_SIZE>` | `4` | `16` |
    | `<LOCAL_RANK>` | PP node rank: `0`–`3` for P0–P3 | DP rank: `0`–`3` for D0–D3 |
    | `<PD_MASTER_IP>` | P0 IP, shared by all four Prefill nodes | D0 IP, shared by all four Decode nodes |
    | `<DP_RPC_PORT>` | Prefill master port, shared by all four Prefill nodes | Decode RPC port, shared by all four Decode nodes |
    | `<VLLM_START_PORT>` | API start port on this node; register P0's port with the Proxy | API start port on this node; register each Decode node's port with the Proxy |

    On every Prefill node, including rank 0, `<PD_MASTER_IP>` and `<DP_RPC_PORT>` are passed to `--master-addr` and `--master-port`, and `<LOCAL_RANK>` is passed to `--node-rank`. Add `--headless` only to the P1–P3 templates. Keep PP4, PCP4, TP4, layer partition `25,25,24,19`, and model paths consistent.

    Configure separate master addresses, RPC ports, and API port ranges for the Prefill and Decode groups. Keep `--dp-size-local 1` on both roles to launch one template process per node. Start rank 0 of each group before the other nodes. Each API port registered with the Proxy must match that node's actual launch port.

    **Start the Proxy**

    Once the P0 API and all four Decode APIs are ready, run the following command in the configured environment on the Proxy node:


    ```bash
    python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
        --host 0.0.0.0 \
        --port '<PROXY_PORT>' \
        --workers 1 \
        --prefiller-hosts '<P0_IP>' \
        --prefiller-ports '<P0_API_PORT>' \
        --decoder-hosts '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' \
        --decoder-ports '<D0_API_PORT>' '<D1_API_PORT>' '<D2_API_PORT>' '<D3_API_PORT>'
    ```

    Register only P0 as the Prefill service. Send client inference requests to the Proxy. Use the Decode APIs for health checks, metrics, and profiling control.

    **Key PD Settings**

    | Setting | A3 Prefill | A3 Decode |
    |---|---|---|
    | DP / TP / PP | `1 / 4 / 4` | `4 / 16 / 1` |
    | PCP / DCP | `4 / 1` | `1 / 16` |
    | `VLLM_PP_LAYER_PARTITION` | `25,25,24,19` | Unset |
    | `--block-size` | `768` | `768` |
    | `--cp-kv-cache-interleave-size` | Not explicitly set | `768` |
    | `--max-num-batched-tokens` | `8192` | `8192` |
    | `--max-num-seqs` | `12` | `12` |
    | `HCCL_BUFFSIZE` | `1024` | `1024` |
    | `HCCL_OP_EXPANSION_MODE` | Unset | `AIV` |
    | `--max-model-len` | `204800` | `204800` |
    | `--gpu-memory-utilization` | `0.90` | `0.80` |
    | Graph mode | Eager | `FULL_DECODE_ONLY` |
    | `--quantization` | `ascend` | `ascend` |
    | `--kv-cache-dtype` | `int8` | `int8` |
    | `--attention_config.indexer_kv_dtype` (indexer K cache) | `int8` | `int8` |
    | `enable_fused_mc2` | `0` (MegaMoE disabled) | `0` |
    | `enable_flashcomm1` | `false` | `true` |
    | `enable_shared_expert_dp` | `false` | `false` |
    | `multistream_overlap_shared_expert` | `false` | `true` |
    | `enable_mlapo` | Not explicitly set | `true` |
    | `scheduler_config.recompute_scheduler_enable` | Not explicitly set | `true` |
    | Prefix Cache | Enabled | Enabled |
    | Model Runner | V2 | V2 |
    | KV connector | `MooncakeConnectorV2` | `MooncakeConnectorV2` |
    | Draft TP (optional DSpark3) | `4` | `16` |
    | Draft `enforce_eager` (optional DSpark3) | `true` | `false` |
    | Draft KV dtype (optional DSpark3) | `bfloat16` | `bfloat16` |
    | `num_speculative_tokens` (optional DSpark3) | `3` | `3` |

    For 1M context, change only `--max-model-len` to `1048576` on both roles and keep all other settings unchanged. See [Section 5.2](#52-long-context).

=== "Ascend A5"

    Deploy `launch_online_dp.py` and save the appropriate template as `run_dp_template.sh` on every node. Template arguments `$1`–`$7` are the device list, API port, DP size, node rank, group master IP, master/RPC port, and TP size. Prefill uses TP1 × PCP8, so its template explicitly exposes all eight devices; Decode uses TP8 and the device list supplied by the launcher.

    ```bash
    python launch_online_dp.py \
        --dp-size '<DP_SIZE>' \
        --tp-size '<TP_SIZE>' \
        --dp-size-local 1 \
        --dp-rank-start '<LOCAL_RANK>' \
        --dp-address '<PD_MASTER_IP>' \
        --dp-rpc-port '<DP_RPC_PORT>' \
        --vllm-start-port '<VLLM_START_PORT>'
    ```

    | Placeholder | A5 Prefill | A5 Decode |
    |---|---|---|
    | `<DP_SIZE>` | `1` | `4` |
    | `<TP_SIZE>` | `1` | `8` |
    | `<LOCAL_RANK>` | PP node rank: `0`–`3` for P0–P3 | DP rank: `0`–`3` for D0–D3 |
    | `<PD_MASTER_IP>` | P0 IP, shared by all four Prefill nodes | D0 IP, shared by all four Decode nodes |
    | `<DP_RPC_PORT>` | Prefill master port, shared by all four Prefill nodes | Decode RPC port, shared by all four Decode nodes |
    | `<VLLM_START_PORT>` | Local API start port; register only P0 with the Proxy | Local API start port; register every Decode node with the Proxy |

    Configure separate master addresses, RPC ports, and API port ranges for Prefill and Decode. Keep `--dp-size-local 1` on both roles. The Prefill template maps `$4` to `--node-rank` and `$5/$6` to `--master-addr/--master-port`, adding `--headless` automatically for nonzero ranks. Keep PP4 / PCP8 / TP1, layer partition `24,24,24,21`, and model paths consistent across the four Prefill nodes. Start rank 0 of each group before its other nodes.

    **Start the Proxy**

    After the P0 API and all four Decode APIs are ready, register these five addresses with the Proxy. Each API port below must match that node's launch command. Send client requests to the Proxy using model name `kimi-k3.1-pro`.

    ```bash
    python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
        --host 0.0.0.0 \
        --port '<PROXY_PORT>' \
        --workers 1 \
        --prefiller-hosts '<P0_IP>' \
        --prefiller-ports '<P0_API_PORT>' \
        --decoder-hosts '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' \
        --decoder-ports '<D0_API_PORT>' '<D1_API_PORT>' '<D2_API_PORT>' '<D3_API_PORT>'
    ```

    **Key PD Settings**

    | Setting | A5 Prefill | A5 Decode |
    |---|---|---|
    | DP / TP / PP | `1 / 1 / 4` | `4 / 8 / 1` |
    | PCP / DCP | `8 / 1` | `1 / 8` |
    | VLLM_PP_LAYER_PARTITION | `24,24,24,21` | — |
    | `--block-size` / `--cp-kv-cache-interleave-size` | `768 / 768` | `768 / 768` |
    | `--max-model-len` | `140000` | `140000` |
    | `--max-num-batched-tokens` | `16384` | `768` |
    | `--max-num-seqs` | `64` | `64` |
    | `--gpu-memory-utilization` | `0.90` | `0.92` |
    | `--kv-cache-dtype` / `--attention_config.indexer_kv_dtype` | `fp8 / fp8` | `fp8 / fp8` |
    | `HCCL_OP_EXPANSION_MODE` / `HCCL_BUFFSIZE` | `CCU_SCHED / 2000` | `CCU_SCHED / 800` |
    | Graph mode | Eager | `FULL_DECODE_ONLY` |
    | Draft TP / num_speculative_tokens | `1 / 3` | `8 / 3` |
    | Draft enforce_eager / kv_cache_dtype | `false / auto` | `false / auto` |
    | `--tokenizer-mode` | `kimi_k3` | `kimi_k3` |

### 5.2 Long-Context and 1M PD Separation Deployment {#52-long-context}

#### 5.2.1 Create the Engine Templates

=== "Ascend A3"

    A3 1M deployment uses the same eight-node 4P4D topology as Section 5.1: PP4 / PCP4 / TP4 on Prefill and DP4 / DCP16 / TP16 on Decode. The basic configuration already enables DCP16. Change only `--max-model-len` to `1048576` on both roles and keep all other settings unchanged.

    The 1M limit includes both input and output tokens. Reserve space for the generated response.

    To enable DSpark3, replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of the A3 draft model listed in Section 3.1 and add the role-specific options from Section 5.1. Use the same draft checkpoint on both roles and the same directory path on every node. Complete Prefill and Decode templates and launch and verification instructions are provided below.

    === "Prefill"

        Save the 1M Prefill template below as `run_dp_template.sh` on each Prefill node. Fill in the local IP, network interface, model path, KV port, and HCCL port settings as described in Section 5.1.1. Add `--headless` to the `vllm serve` command on P1–P3.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        KV_PORT='<PREFILL_KV_PORT>'
        nic_name='<PREFILL_NIC_NAME>'
        local_ip='<PREFILL_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD HCCL_OP_EXPANSION_MODE VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_IF_BASE_PORT='<PREFILL_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<PREFILL_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        # TP4 x PCP4 requires all 16 local devices; the launcher passes only TP devices in $1.
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export OMP_NUM_THREADS=1
        export OMP_PROC_BIND=false
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export VLLM_PP_LAYER_PARTITION="25,25,24,19"
        export FLA_STABLE_DEBUG_DESC=0

        vllm serve '<YOUR_MODEL_PATH>' \
            --host 0.0.0.0 \
            --port "$2" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "$3" \
            --pipeline-parallel-size 4 \
            --prefill-context-parallel-size 4 \
            --decode-context-parallel-size 1 \
            --nnodes 4 \
            --node-rank "$4" \
            --distributed-executor-backend mp \
            --data-parallel-backend mp \
            --master-addr "$5" \
            --master-port "$6" \
            --tensor-parallel-size "$7" \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 12 \
            --enforce-eager \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --block-size 768 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --enable-prefix-caching \
            --additional-config '{"enable_flashcomm1":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":0,"enable_shared_expert_dp":false}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config \
            '{
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_producer",
              "kv_port": "'"$KV_PORT"'",
              "kv_connector_extra_config": {
                "prefill": {
                  "dp_size": 1,
                  "tp_size": 4,
                  "pp_size": 4,
                  "pcp_size": 4,
                  "dcp_size": 1
                },
                "decode": {
                  "dp_size": 4,
                  "tp_size": 16,
                  "pp_size": 1,
                  "pcp_size": 1,
                  "dcp_size": 16
                }
              }
            }'
        ```

    === "Decode"

        Save the 1M Decode template below as `run_dp_template.sh` on each Decode node. Fill in the local IP, network interface, model path, KV port, and HCCL port settings as described in Section 5.1.1.

        ```bash
        #!/usr/bin/env bash
        set -euo pipefail

        KV_PORT='<DECODE_KV_PORT>'
        nic_name='<DECODE_NIC_NAME>'
        local_ip='<DECODE_LOCAL_IP>'

        unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
        unset LD_PRELOAD VLLM_PP_LAYER_PARTITION

        export HCCL_IF_IP="$local_ip"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_IF_BASE_PORT='<DECODE_HCCL_BASE_PORT>'
        export HCCL_HOST_SOCKET_PORT_RANGE='<DECODE_HCCL_PORT_RANGE>'
        export HCCL_NPU_SOCKET_PORT_RANGE=auto
        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export OMP_NUM_THREADS=1
        export OMP_PROC_BIND=false
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export VLLM_HOST_IP="$local_ip"
        export FLA_STABLE_DEBUG_DESC=0

        vllm serve '<YOUR_MODEL_PATH>' \
            --host 0.0.0.0 \
            --port "$2" \
            --quantization ascend \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size "$3" \
            --data-parallel-size-local 1 \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --distributed-executor-backend mp \
            --tensor-parallel-size "$7" \
            --pipeline-parallel-size 1 \
            --prefill-context-parallel-size 1 \
            --decode-context-parallel-size 16 \
            --cp-kv-cache-interleave-size 768 \
            --block-size 768 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 1048576 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 12 \
            --trust-remote-code \
            --gpu-memory-utilization 0.80 \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --enable-prefix-caching \
            --additional-config '{"enable_flashcomm1":true,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":false,"enable_mlapo":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config \
            '{
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": "'"$KV_PORT"'",
              "kv_connector_extra_config": {
                "prefill": {
                  "dp_size": 1,
                  "tp_size": 4,
                  "pp_size": 4,
                  "pcp_size": 4,
                  "dcp_size": 1
                },
                "decode": {
                  "dp_size": 4,
                  "tp_size": 16,
                  "pp_size": 1,
                  "pcp_size": 1,
                  "dcp_size": 16
                }
              }
            }'
        ```

=== "Ascend A5"

    A5 1M deployment uses the basic eight-node 4P4D topology: DP1 / PP4 / PCP8 / TP1 on Prefill and DP4 / TP8 / DCP8 on Decode. Set `--max-model-len 1048574` on both Prefill and Decode and retain the other basic settings.

    The 1M limit includes both input and output tokens. Reserve space for the generated response.

    The A5 basic and 1M templates enable DSpark3 with the same draft checkpoint on both roles, draft TP `1/8` on Prefill/Decode matching the target TP on each role, three speculative tokens, draft `enforce_eager=false`, and `kv_cache_dtype=auto`. The Prefill target model retains `--enforce-eager`. Replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of the corresponding draft checkpoint from Section 3.1.

    The templates use `--tokenizer-mode kimi_k3`. For reasoning parsing and tool calling, also configure `--reasoning-parser kimi_k3`, `--tool-call-parser kimi_k3`, and `--enable-auto-tool-choice` together as described in Section 10.

    Fill in a unique `<PREFILL_ENGINE_ID>` or `<DECODE_ENGINE_ID>` for each engine. Use distinct node ranks for P0–P3; the template automatically adds `--headless` on P1–P3.

    === "Prefill"

        Save the 1M Prefill template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        #!/usr/bin/env bash
        set -e

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"
        KV_PORT="<PREFILL_KV_PORT>"
        ENGINE_ID="<PREFILL_ENGINE_ID>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        node_rank="$4"
        master_addr="$5"
        master_port="$6"
        headless_args=()
        if (( node_rank > 0 )); then
            headless_args=(--headless)
        fi

        # TP1 x PCP8 uses all eight local devices; the launcher passes only TP devices in $1.
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=2000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_ASCEND_ENABLE_MLAPO=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_PP_LAYER_PARTITION=24,24,24,21

        vllm serve "<YOUR_MODEL_PATH>" \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --tensor-parallel-size "$7" \
            --prefill-context-parallel-size 8 \
            --nnodes 4 \
            --node-rank "$node_rank" \
            --master-addr "$master_addr" \
            --master-port "$master_port" \
            --pipeline-parallel-size 4 \
            "${headless_args[@]}" \
            --block-size 768 \
            --cp-kv-cache-interleave-size 768 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 1048574 \
            --max-num-batched-tokens 16384 \
            --gpu-memory-utilization 0.90 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --enforce-eager \
            --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":0,"enable_force_eplb":false}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_producer",
          "kv_port": "'"$KV_PORT"'",
          "engine_id": "'"$ENGINE_ID"'",
          "kv_connector_extra_config": {
            "prefill": {
              "pp_size": 4,
              "pcp_size": 8,
              "dp_size": 1,
              "tp_size": 1
            },
            "decode": {
              "dp_size": 4,
              "tp_size": 8
            }
          }
        }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

    === "Decode"

        Save the 1M Decode template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        #!/usr/bin/env bash
        set -e

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY

        nic_name="<DECODE_NIC_NAME>"
        local_ip="<DECODE_LOCAL_IP>"
        KV_PORT="<DECODE_KV_PORT>"
        ENGINE_ID="<DECODE_ENGINE_ID>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1

        vllm serve "<YOUR_MODEL_PATH>" \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --tensor-parallel-size "$7" \
            --decode-context-parallel-size 8 \
            --block-size 768 \
            --cp-kv-cache-interleave-size 768 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 1048574 \
            --max-num-batched-tokens 768 \
            --gpu-memory-utilization 0.92 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"recompute_scheduler_enable":true}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_consumer",
          "kv_port": "'"$KV_PORT"'",
          "engine_id": "'"$ENGINE_ID"'",
          "kv_connector_extra_config": {
            "prefill": {
              "pp_size": 4,
              "pcp_size": 8,
              "dp_size": 1,
              "tp_size": 1
            },
            "decode": {
              "dp_size": 4,
              "tp_size": 8
            }
          }
        }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

#### 5.2.2 Start and Verify the Service

=== "Ascend A3"

    Use the 1M templates above and the A3 launch commands in Section 5.1 to start the engines and Proxy.

    Check the logs for model length `1048576`, PCP4 / TP4 on Prefill, and DCP16 / TP16 on Decode. First check the service and complete a short request as described in Section 6, then validate long requests through the Proxy. Total input and output tokens must remain within the configured limit. Record the actual lengths, concurrency, memory usage, and request completion status.

=== "Ascend A5"

    Use the role-specific templates in this section with the A5 launcher and Proxy commands in Section 5.1.2. Check that both roles report maximum model length `1048574` and that Decode uses DCP8. Validate a short request first, then long requests through the Proxy, keeping total input and output tokens within the configured limit.

### 5.3 Pooled PD Separation Deployment {#53-pooled-pd}

Kimi K3.1 Pro uses the same pooled common-service setup procedure as K3: start MetaService and a standalone MemCache process on every node, then start the platform-specific pooled Prefill and Decode engines.

#### 5.3.1 Prepare the MF Components

The vLLM-Ascend image includes `memcache_hybrid` and `memfabric_hybrid`. Check their versions and installation locations with:

```bash
python -m pip show memcache_hybrid memfabric_hybrid
```

The `memcache_hybrid/config` directory under the `Location` reported for `memcache_hybrid` is represented below by `<MEMCACHE_CONFIG_DIR>`. It contains `mmc-meta.conf` and `mmc-local.conf`.

To install other versions, run:

```bash
python -m pip install "memfabric_hybrid==<MEMFABRIC_VERSION>"
python -m pip install "memcache_hybrid==<MEMCACHE_VERSION>"
```

Replace the version placeholders with the required compatible versions. If online installation is unavailable, download packages from [PyPI](https://pypi.org/) and install them offline. To install an unreleased version, build it from source by following the [MemCache installation guide](https://gitcode.com/Ascend/memcache/blob/master/doc/install_run.md).

#### 5.3.2 Prepare the MemCache Configuration Files

Select one node to run MetaService and replace `<META_SERVICE_IP>` in `<MEMCACHE_CONFIG_DIR>/mmc-meta.conf` with that node's service IP:

```ini
ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:6000
ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:8000
```

On every Prefill and Decode node, configure `<MEMCACHE_CONFIG_DIR>/mmc-local.conf` with the same MetaService IP and check the following settings:

```ini
ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_sdma
ock.mmc.local_service.dram.size = 0GB
ock.mmc.local_service.max.dram.size = 1024GB
```

Use [mem_scan.py](https://gitcode.com/Ascend/memfabric_hybrid/blob/master/src/smem/python/memfabric_hybrid/memfabric_hybrid/mem_scan.py) to check available memory on every node. The example below assumes at least 600 GB of available memory. Create `<MEMCACHE_CONFIG_DIR>/mmc-local-standalone.conf` on each node and adjust its DRAM capacity to the memory available on that node:

```ini
# MetaService node IP
ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:5000
ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:6000

# Log level: debug, info, warn, error
ock.mmc.log_level = info

# Maximum supported rank count; changing this after ranks connect requires a MetaService restart
ock.mmc.local_service.world_size = 256

# device_sdma is the typical A3 intra-SuperPod transport
ock.mmc.local_service.protocol = device_sdma

# DRAM capacity provided by the standalone LocalService
ock.mmc.local_service.dram.size = 600GB
ock.mmc.local_service.max.dram.size = 1024GB
```

#### 5.3.3 Start MetaService

On the selected MetaService node, set the absolute path of `mmc-meta.conf` and start the service:

```bash
export MMC_META_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-meta.conf"
python3 -c "from memcache_hybrid import MetaService; MetaService.main()"
```

Keep this process running and ensure that TCP ports `5000` and `6000` are reachable from all Prefill and Decode nodes. If metrics are enabled, also make port `8000` reachable where needed. Update every node's configuration if you change the ports.

#### 5.3.4 Start the Standalone MemCache Processes

Create `memcache_standalone.py` on every Prefill and Decode node:

```python
import time

from memcache_hybrid import DistributedObjectStore


if __name__ == "__main__":
    store = DistributedObjectStore()
    result = store.init(0)
    if result != 0:
        print(f"Failed to initialize MemCache, result = {result}", flush=True)
        raise SystemExit(1)
    print("Successfully initialized MemCache.", flush=True)

    while True:
        time.sleep(1)
```

Specify the standalone cache configuration and start one MemCache process on every node:

```bash
export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local-standalone.conf"
python3 memcache_standalone.py
```

Wait until all nodes print `Successfully initialized MemCache.` before starting the vLLM engines.

#### 5.3.5 Create the Engine Templates

=== "Ascend A3"

    The A3 templates in Section 5.1 configure PD transfer only. Pooled deployment requires a cache-pool connector, lookup identifiers, and MemCache configuration on top of the existing PCP4 / DCP16 topology.

    To enable DSpark3, replace `<YOUR_DRAFT_MODEL_PATH>` with the local directory of the A3 draft model listed in Section 3.1. Use the same draft checkpoint on both roles and the same directory path on every node.

    <span style="color:#c00000;font-weight:700">[TODO: A3 pooled engine configuration (cache-pool connector and lookup identifiers)]</span>

=== "Ascend A5"

    The A5 pooled templates use `MultiConnector`, combining `MooncakeConnectorV2` for P/D transfer with `AscendStoreConnector` for the MemCache pool, with `use_layerwise=false`. Prepare the shared services as described in Sections 5.3.1–5.3.4, using a transport protocol and DRAM capacity appropriate for the actual A5 environment.

    !!! important "Pending Confirmation"

        The supplied Prefill launch command does not configure PP/PCP, but both connectors describe Prefill as `PP4 / PCP8 / DP1`. The source topology settings are retained. Reconcile the launch and connector topologies and confirm the lookup identifiers before deploying the pooled configuration. Both Prefill and Decode use maximum length `172032`.

    The A5 templates already enable DSpark3. Fill in the corresponding draft checkpoint path from Section 3.1. Both roles use the same draft checkpoint, draft TP `$7` (8 in this configuration) matching the target TP on each role, three speculative tokens, draft `enforce_eager=false`, and `kv_cache_dtype=auto`. The Prefill target model retains `--enforce-eager`. The A5 tokenizer, reasoning parser, and tool-call parser all use `kimi_k3`.

    === "Prefill"

        Save the Pooled Prefill template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        KV_PORT="<PREFILL_KV_PORT>"
        LOOKUP_RPC_PORT=0

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        unset all_proxy ALL_PROXY LD_PRELOAD
        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"

        export DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"
        export HCCL_IF_IP=${local_ip}
        export VLLM_HOST_IP=${local_ip}
        export GLOO_SOCKET_IFNAME=${nic_name}
        export TP_SOCKET_IFNAME=${nic_name}
        export HCCL_SOCKET_IFNAME=${nic_name}
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export ASCEND_RT_VISIBLE_DEVICES=$1
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTHONHASHSEED=0
        export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:$LD_LIBRARY_PATH
        export VLLM_ASCEND_ENABLE_MLAPO=0
        unset VLLM_PP_LAYER_PARTITION

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":'"$7"',"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve "<YOUR_MODEL_PATH>" \
            --host 0.0.0.0 \
            --port $2 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size $3 \
            --data-parallel-rank $4 \
            --data-parallel-address $5 \
            --data-parallel-rpc-port $6 \
            --tensor-parallel-size $7 \
            --enable-expert-parallel \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 172032 \
            --max-num-batched-tokens 16384 \
            --max-num-seqs 64 \
            --gpu-memory-utilization 0.85 \
            --enforce-eager \
            --allowed-local-media-path / \
            --trust-remote-code \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 0 \
            --enable-prefix-caching \
            --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config \
            '{
                "kv_connector": "MultiConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_role": "kv_producer",
                            "kv_connector": "MooncakeConnectorV2",
                            "kv_port": "'"$KV_PORT"'",
                            "kv_connector_extra_config": {
                                "prefill": {
                                    "pp_size": 4,
                                    "pcp_size": 8,
                                    "dp_size": 1,
                                    "tp_size": '"$7"'
                                },
                                "decode": {
                                    "dp_size": 4,
                                    "tp_size": '"$7"'
                                }
                            }
                        },
                        {
                            "kv_connector": "AscendStoreConnector",
                            "kv_role": "kv_producer",
                            "kv_connector_extra_config": {
                                "backend": "memcache",
                                "use_layerwise": false,
                                "lookup_rpc_port": "'"$LOOKUP_RPC_PORT"'"
                            }
                        }
                    ]
                }
            }'
        ```

    === "Decode"

        Save the Pooled Decode template below as `run_dp_template.sh` on the corresponding nodes. Fill in the local IP, network interface, KV port, and target and draft model paths, and replace `<PROFILER_OUTPUT_DIR>` with a writable profiling output directory.

        ```bash
        KV_PORT="<DECODE_KV_PORT>"
        LOOKUP_RPC_PORT=$(($4 + 4))
        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        unset all_proxy ALL_PROXY LD_PRELOAD
        nic_name="<DECODE_NIC_NAME>"
        local_ip="<DECODE_LOCAL_IP>"

        export DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"
        export HCCL_IF_IP=${local_ip}
        export VLLM_HOST_IP=${local_ip}
        export GLOO_SOCKET_IFNAME=${nic_name}
        export TP_SOCKET_IFNAME=${nic_name}
        export HCCL_SOCKET_IFNAME=${nic_name}
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export ASCEND_RT_VISIBLE_DEVICES=$1
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTHONHASHSEED=0
        export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:$LD_LIBRARY_PATH
        unset VLLM_PP_LAYER_PARTITION

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":'"$7"',"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve "<YOUR_MODEL_PATH>" \
            --host 0.0.0.0 \
            --port $2 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size $3 \
            --data-parallel-rank $4 \
            --data-parallel-address $5 \
            --data-parallel-rpc-port $6 \
            --tensor-parallel-size $7 \
            --decode-context-parallel-size 8 \
            --block-size 768 \
            --cp-kv-cache-interleave-size 768 \
            --enable-expert-parallel \
            --served-model-name kimi-k3.1-pro \
            --max-model-len 172032 \
            --max-num-batched-tokens 768 \
            --max-num-seqs 40 \
            --gpu-memory-utilization 0.91 \
            --allowed-local-media-path / \
            --trust-remote-code \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 0 \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --enable-prefix-caching \
            --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
            --kv-transfer-config \
            '{
                "kv_connector": "MultiConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_role": "kv_consumer",
                            "kv_connector": "MooncakeConnectorV2",
                            "kv_port": "'"$KV_PORT"'",
                            "kv_connector_extra_config": {
                                "prefill": {
                                    "pp_size": 4,
                                    "pcp_size": 8,
                                    "dp_size": 1,
                                    "tp_size": '"$7"'
                                },
                                "decode": {
                                    "dp_size": 4,
                                    "tp_size": '"$7"'
                                }
                            }
                        },
                        {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "backend": "memcache",
                            "use_layerwise": false,
                            "lookup_rpc_port": "'"$LOOKUP_RPC_PORT"'"
                        }
                    }
                ]
            }
        }'
        ```

#### 5.3.6 Start the Engines and Proxy

=== "Ascend A5"

    Start MetaService, then the standalone MemCache processes on all nodes. Once the cache services are ready, set the following environment variable in each engine's launch shell to select its `mmc-local.conf`:

    ```bash
    export MMC_LOCAL_CONFIG_PATH="<MEMCACHE_CONFIG_DIR>/mmc-local.conf"
    ```

    After resolving the topology discrepancy above, start the pooled P/D engines with matching `launch_online_dp.py` arguments, then start the Proxy. The source scripts set Prefill `LOOKUP_RPC_PORT=0` and Decode to `$4 + 4`; these identifiers must match the final DP topology.

## 6 Functional Verification

### 6.1 Text and Multimodal Requests

Once the P/D engines and Proxy are ready, replace `<PROXY_IP>` and `<PROXY_PORT>` with the actual service address and the port used to start the Proxy. Both the request's `model` field and `--served-model-name` are `kimi-k3.1-pro`.

```bash
curl "http://<PROXY_IP>:<PROXY_PORT>/v1/models"

curl "http://<PROXY_IP>:<PROXY_PORT>/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kimi-k3.1-pro",
    "messages": [{"role": "user", "content": "Introduce yourself in one sentence."}],
    "max_tokens": 1024
  }'
```

Image request example (replace `<IMAGE_URL_OR_DATA_URL>` with an accessible image URL or a valid image data URL):

```bash
curl "http://<PROXY_IP>:<PROXY_PORT>/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "kimi-k3.1-pro",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "<IMAGE_URL_OR_DATA_URL>"}
                },
                {
                    "type": "text",
                    "text": "Describe the image."
                }
            ]
        }],
        "max_tokens": 1024,
        "temperature": 1.0,
        "top_p": 0.95
    }'
```

The request should return HTTP 200, with generated content in the response's `choices` field. For image requests, the response should match the image. If generation stops at the output token limit, adjust the output budget for the reasoning mode in use.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

1. Refer to the [AISBench guide](../../developer_guide/evaluation/using_ais_bench.md) to prepare the environment and evaluation configuration.
2. Run evaluation through the Proxy API and save the configuration, generated outputs, and evaluation report.
3. When comparing results, keep the model and tokenizer revisions, chat template, sampling settings, output length, dataset, and evaluation-tool version fixed.

## 8 Performance Evaluation

### 8.1 Using AISBench

Refer to the [AISBench performance evaluation guide](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) to prepare the environment and test configuration.

### 8.2 Using vLLM Benchmark

Prepare the workload according to `vllm bench serve --help` for the vLLM version in use, and continue to send requests through the Proxy. Use the documented evaluation settings for the test data, concurrency, lengths, caching, and result paths.

Before comparing performance results obtained with different clients or DSpark configurations, check that the measurement methods and metric definitions are consistent.

## 9 Performance Tuning

### 9.1 Recommended Configurations

The recommended configurations are those listed in [Chapter 5, Online Service Deployment](#5-online-service-deployment).

### 9.2 Tuning Guide

Use the deployment settings above as a baseline. Adjust `max-model-len`, `max-num-seqs`, `max-num-batched-tokens`, and `gpu-memory-utilization` together for the target workload.

Refer to the [performance tuning guide](../../developer_guide/performance_and_debug/optimization_and_tuning.md) and [feature matrix](../../user_guide/support_matrix/feature_matrix.md) for additional guidance.

## 10 FAQ

For common environment, installation, and parameter questions, refer to the [public FAQ](../../faqs.md).

- **Q: Which multimodal inputs are supported by the current Kimi K3.1 Pro implementation?** A: This guide provides configuration and verification examples for image input. See Section 6.

- **Q: Which server options are required for Kimi K3.1 Pro reasoning and tool calling?** A: Configure `--tokenizer-mode`, `--enable-auto-tool-choice`, `--reasoning-parser`, and `--tool-call-parser` together. Use `kimi_k3` for the tokenizer and parsers on both A3 and A5.

- **Q: How should TP size be selected?** A: The attention-head count in the checkpoint must be divisible by TP size. TP also changes the KDA state layout and expert placement; check memory requirements and communication performance together.

- **Q: How is DSpark enabled in PD separation?** A: Download the platform-specific DSpark draft checkpoint from Section 3.1 and replace `<YOUR_DRAFT_MODEL_PATH>` in both templates with its local directory. Apply the role-specific `--speculative-config` from Section 5.1, 5.2, or 5.3. Keep the draft checkpoint and `num_speculative_tokens` identical on both sides, and retain `--enforce-eager` for the Prefill target model.
