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
