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
export VLLM_ASCEND_ENABLE_MLAPO=1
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
    --reasoning-parser kimi_k31 \
    --tool-call-parser kimi_k31 \
    --tokenizer-mode kimi_k31 \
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
    --max-model-len 140000 \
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
    --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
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
