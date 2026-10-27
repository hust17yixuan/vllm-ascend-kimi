# K3.1 A5 DSA MLAPO 接入

本 PR 在 A5 MXFP8 投影、FP8 packed KV 下使能 DCP/PCP/DSA-CP 的
MLA Prolog，并让 K3.1 NoPE 路径跳过 Q/K 位置旋转。它复用 CANN 算子，
不增加设备 kernel，也不对 MLAPO 的真实 12/96 heads 做 padding。

## 部署接口基线

2026-10-27 检查 `141.61.52.179` 的 `9f1d8d1accd2` 容器：

- CANN 目录：`/usr/local/Ascend/cann-9.2.0`。
- `share/info/ops_transformer/version.info`：`Version=9.2.1`，
  `timestamp=20261021_221618020`。
- PyTorch `2.10.0+cpu`，torch_npu `2.10.0.post7`。
- `torch_npu.npu_mla_prolog_v3` 的 sin/cos 参数仍是必选 Tensor。
- CANN 随包的 `cann_ops_transformer.mla_prolog` 接受成对 None，调用
  `aclnnMlaPrologV4WeightNz`，复用 V3 kernel；`doRope=false` 保留 64 维 tail。
- 安装版 `service_scatter_cache_arch35.h` 在地址计算前检查负 slot，
  仅跳过 cache store，不跳过 Q/query_norm。
- 安装版支持 `cache_mode="TND"` 与 `cache_index=None`，输出当前 KV。

在模型权重准备阶段绑定算子入口。NoPE 或本 PR 的并行路径使用随 CANN
提供的入口，普通 RoPE 非并行路径保持 torch_npu V3。部署必须提供该 CANN
扩展；缺失或接口不兼容时保留原错误，不静默退回重复预处理。

## 张量与计算语义

K3.1 为 `mla_use_nope=true`、`qk_rope_head_dim=64`，两者并不冲突：

```text
score = dot(q_absorbed_512, kv_latent_512) + dot(q_tail_64, k_tail_64)
```

64 维 tail 必须保留。原生 Q 路径直接返回原 view，原生 C8/TQ 的 K 路径也
跳过 `npu_interleave_rope`。融合路径传 `rope_sin=None, rope_cos=None`。
普通 RoPE 模型仍传位置表并执行旋转。

**PD 部署必须同时更新并重启 P/D，不能复用旧版本缓存。** 安装版旧 V3
即使传 `cos=1,sin=0`，仍把 tail 排成偶数维在前、奇数维在后；这不是
逐元素 identity。新 `doRope=false` 直接输出原始顺序。两端共同重排保持
点积不变，但旧 P 的 K-tail 与新 D 的 Q-tail 混配会改变注意力打分。
新版本 P/D 都使用原始顺序，packed K-tail 的 byte 范围仍为 `[512:640]`。

V3 使用既有 NZ 权重与 MX scale，参数为 `weight_quant_mode=3`、
`kv_cache_quant_mode=3`、`query_quant_mode=0`、`ckvkr_repo_mode=1`、
`quant_scale_repo_mode=1`、`tile_size=128`。返回的量化 `q_c [T,1536]`
与 E8M0 scale `[T,48]` 直接复用 indexer tuple 分支。

## 缓存与并行路径

| 路径 | V3 写入目标 | 后续操作 |
| --- | --- | --- |
| 普通 DCP | 真实 PA 历史 KV，保留原 owner/padding slots | 无 current-KV 暂存和额外 scatter |
| PCP 复制 decode | 真实 PA 历史 KV | 不交换当前 KV |
| PCP prefill / sharded decode | 稳定 TND `[T,1,656]` 当前 KV 缓冲 | 保留 PCP gather 和接收端历史 scatter |
| DSA-CP 及其 DCP 组合 | 稳定 TND 当前 KV 缓冲 | TP gather 后按原 slots scatter |

`slot=-1` 表示本 rank 不写该行 KV，不能令整个 query 退出，也不能改成0。
DCP prefill 的历史 KV gather 在实际写入后启动；decode 的 Q gather 仍在
indexer 前启动。KV connector wait/notify、CP token 准备、PCP receiver
slot 重排和 DSA-CP full O-proj 权重调度保持完整。

只有可能交换当前 token KV 的后端才分配 TND workspace，同 cache group 的
顺序层共享模块持有的 non-persistent buffer。纯 DCP 不分配该缓冲；不再
创建连续 `arange` slots。PA 的 INT32→INT64 转换按调度步共享，同一底层
slots 的重复 view 也复用转换结果，新调度步重新生成。

## 剩余小算子

| 项目 | 本 PR 状态 |
| --- | --- |
| 中间 Slice、独立 Norm、q_c 重复量化、KV block quant/pack | 由 V3 整链承担 |
| NoPE Q/K `RotaryPositionEmbedding` | 删除调用；V3 内部也关闭旋转 |
| DCP 暂存 KV 后额外 scatter | 删除，V3 直接写历史 |
| PCP/DSA-CP 连续临时 slots | 删除，改用 TND |
| 原生 NoPE Q-tail 物化 | 打包 wrapper 按真实 backing storage 检查，允许合法 strided view |
| 输入 `DynamicMxQuant` | 保留：安装版 mode3 明确要求外部 `dequant_scale_x` |
| Q gather 前的 head-major packing | 保留一个既有 kernel：安装版分别输出 token-major Q/tail |
| INT32 slots Cast | PA 路径每步共享一次；安装版仍需 INT64 |
| Q/HCCL 通信、PCP/DSA-CP 接收端 scatter | 并行语义仍然需要 |

不把当前 master 的能力推断成部署包已有能力，也不把旧 profiling 中可删除
的耗时预算当成实测收益。

## 验证

CPU composition tests 执行生产方法、模拟 CANN 和 collectives：

```bash
python -m pytest -p no:cacheprovider --confcutdir=tests/ut/attention \
  tests/ut/attention/test_sfa_prolog_v3_parallel_cpu.py -q
```

- 59 项通过：8 个 DCP owner、全负 slots 但 Q 有效、跨页和 cache 哨兵、
  新调度步 slots 更新、无暂存直写、TND 交换、PCP+DCP receiver slots、
  NoPE tail 保留、RoPE 模型不变、合法 view 与非法 stride、早期 Q gather。
- 179 容器完整相关 CPU suites：422 passed，11 failed；11 个失败均在
  原 PR head `dd45835` 上独立复现，涉及已有 indexer/CP 测试初始化或断言。
- 真实安装版 CANN Meta 检查：T=8/32、N=12/96、PA/TND 的8种组合通过，
  Q/tail/q_c/scale shape 与 dtype 正确，单边 sin/cos 被拒绝。
- CANN host C++ 扩展编译/加载成功，结束时 `npu_initialized=false`。
- 183 的真实 NPU 单算子对照：layer 3 真实权重、T=8/32、N=12 下，Q、
  query_norm、scale 严格一致；对旧 tail 做逆排列后逐字节一致，且新 tail
  与独立原生 `npu_quant_matmul` 投影严格一致。负 slots、全负 slots、
  127/128 与 255/256 页界写入、未选 cache 哨兵均通过。此项未计时。

CPU/Meta 检查与上述单算子对照不替代真实多 rank 通信或 ACLGraph replay。
两机减层 PD 验证及 2 秒 profiling 记录于任务验收报告。
