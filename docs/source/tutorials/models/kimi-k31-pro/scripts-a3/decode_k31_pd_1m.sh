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
          "dcp_size": 1,
          "pp_layer_partition": "25,25,24,19"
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
