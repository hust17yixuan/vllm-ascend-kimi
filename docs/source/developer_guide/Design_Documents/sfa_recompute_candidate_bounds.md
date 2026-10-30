# SFA 重计算场景的候选索引边界保护设计与 PR 分析

日期：2026 年 10 月 31 日。状态：Draft，CPU 回归通过，NPU 和事故因果验证待完成。

本 PR 为 A5 原生 DCP QLI 到 QSFA 的框架边界增加候选有效性约束，阻断过期、越界、非因果和 padding 候选进入分布式 TopK。它是可审阅的防护修复，不是已经证明的事故唯一根因修复。生产事故的输入张量尚未取得，不能据此宣布原事故已经解决。

## 1 证据范围与版本

事故事实来自用户提供的 `ROOT-CAUSE.txt`，不是本轮重新采集的 plog。本轮实际检查了私仓源代码、两个相关 PR 的提交，以及本地可用的事故 vLLM 提交中的块表实现。报告内提到的单算子测试属于先前工作，本轮没有重复执行，也不计为本 PR 的通过证据。

| 对象 | 版本与本轮核验状态 |
| --- | --- |
| 报告中的 vLLM | `ced6857afa0ea7b2e3f0846a62e1394e90f15607`；本地 Git 对象存在，读取了对应 `block_table.py` |
| 报告中的 vLLM Ascend | `2b912f02a03f2a7834a86576706ce9f21ed186fa`；私仓无法按此 SHA fetch，事故容器只读访问未成功，未取得该提交完整源码 |
| 本 PR 基线 | 私仓 `releases/v0.30.0`，`2a326a4fa`，包含 #43、#54 和后续 #61 |
| #43 | `d6fb1f560735647442d8bc6d1e9d06046c4c5e92`，原生 QSFA heads 与 packed DCP query |
| #54 | `acc7ded15fc7b0b32fd87962f768b5eead0d69d2`，QSFA heads 1 到 128 及 split-G 修改 |

因此，下面“代码确认”指本 PR 基线；事故分支的行为除明确核验的 vLLM 文件外，仍依赖原报告。尤其不能把故障回退分支与当前发布分支视为逐文件相同。回移前必须核对 #40 回退涉及的文件与目标分支 diff。

## 2 对报错分析报告的判断

报告对故障层次的区分是合理的。首要故障是 `KvQuantSparseFlashAttentionVllm` 的非法 GM 读及设备 page fault，`507011`、event synchronize、EngineDeadError、HCCL 清理失败属于错误显现或后续传播。不能根据 `AIX_LINK_ERROR` 的名称把根因改判为网络问题。

报告给出的时间线为北京时间 02:11:32 抢占并送回 P 重算，02:11:59.566980 开始报告设备错误，相隔约 27 秒。这证明时间相邻，不证明同一请求、同一层、同一步存在因果链。98.2% KV 使用率说明内存压力，也不等于此次直接发生分配 OOM。

故障模板信息 B=30、T=120、H=96、K=2048、block size=128、表宽=137，与 DSpark3 的四 token verify 形状自洽；它不证明每个请求的实际 query length 都是 4，也不排除 padding。表宽 137 对应局部索引寻址容量 17536 个 token，但每个请求实际可读长度通常小于等于此容量。

反汇编中 KV 搬运指令与 `CopyInKvSparse → CopyInSingleKv` 路径吻合。仍缺少故障当步的 sparse index、block ID、请求行映射、分配代次和通用寄存器值，因此尚不能唯一选择以下解释：

1. QLI 某行/某尾部未正确写入，或产生了错误的正候选。
2. QLI、QSFA 或 query 之间的请求行映射/局部长度不一致。
3. 有效逻辑索引遇到错误的物理块号或生命周期竞争。
4. native96 / split-G 的算子缺陷，或其他内存损坏。

先前合法输入的 eager/graph 测试没有复现 page fault，削弱了“只要 native96 就必现”的判断，但没有覆盖完整 QLI、跨 rank TopK、调度抢占和 KV 释放复用链。padded128 的 LSE 偏差是另一项数值现象，不能拿来充当 native96 非法访问的复现。

## 3 框架调用链与契约

```text
RecomputeScheduler：offload 失败 → 结束 D 端请求 → 返回 P 重算
    ↓ 批次可能缩小、行重排、槽位复用、长度改变
MRv2 prepare_inputs / prepare_attn
    → idx_mapping / input_block_tables
    → query_start_loc / global seq_lens
    → QLI local lengths / SFA local lengths
    ↓
ModelAclGraphManager.run_fullgraph
    → 图内 QLI metadata producer 与等待依赖
    → 原生 A5 DCP QLI：local IDs + BF16 scores
    → 本 PR：按本轮设备元数据校验候选
    → local sort / pack / all_gather / distributed TopK
    → owner-local compaction
    → QSFA sparse_mode=0 → DCP 输出合并
```

关键源码位置如下，行号以本 PR 初始基线/改动后的对应文件为准：

| 源码 | 关注点 |
| --- | --- |
| `vllm_ascend/core/recompute_scheduler.py::_preempt_or_recompute` | offload 不可用时走 `_finish_recomputed_request`，与成功 offload 后本地 preempt/resume 是两条路径 |
| `vllm_ascend/worker/v2/model_runner.py::prepare_inputs` | idx_mapping、positions、seq_lens 和持久输入缓冲区 |
| `vllm_ascend/worker/v2/aclgraph_utils.py::ModelAclGraphManager` | SFA 使用 `_graph_relay`；不能只检查 MRv1 wrapper |
| `vllm_ascend/worker/device_metadata.py::TargetDeviceMetadata` | producer 与消费依赖在 FULL 图中捕获；finish_replay 清理 Python 管理状态 |
| `vllm_ascend/attention/indexer.py::AscendSFAIndexerMetadataBuilder` | 持久 `_sharded_seq_buffers`、global/local lengths 的区分 |
| `vllm_ascend/device/device_op.py::A5DeviceAdaptor.indexer_select_dcp_candidates` | 原生 QLI 输出边界，也是本 PR 唯一生产调用接入点 |
| `vllm_ascend/attention/context_parallel/sharded_indexer.py::distributed_topk` | 先本地排序，再打包、交换和合并 |
| `vllm_ascend/ops/triton/sharded_indexer.py::_pack_candidates` | 原先仅要求索引非负、分数有限，没有本轮长度上界 |
| `vllm_ascend/attention/context_parallel/sfa_cp.py::_execute_sparse_flash_attention_process` | QSFA 使用 SFA 自己的 local lengths / block table；DCP 为 sparse_mode=0 |
| `csrc/attention/kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_service_vector_mla.h::GetkeyOffset` | 非负 sparse index 直接换算 block-table 槽位和物理地址 |

FULL 图固定的是捕获时的地址、形状、stride 和标量，不是地址中每轮更新的内容。`packed_query.contiguous()` 在捕获内发生时，拷贝节点会随 replay 执行。简单增加 `update_graph_params`、给 `finish_replay` 再提交一次 producer、或者强制关闭图，都没有现有证据支持。

vLLM 事故提交的 `_gather_block_tables_kernel` 对真实请求只写 `num_blocks` 列，padding 行才全清零。真实行尾可能留下历史数据。它是非法逻辑索引的放大条件，不是已经确定的非法索引来源。本 PR 不把清零尾列作为修复主线：越界索引仍然是非法输入，写零也可能造成错误 attention 或 null block 写入问题。

## 4 已确认的缺口与可复现的条件性风险

当前 A5 adaptor 直接返回原生 QLI 的输出。后续 pack 的有效性谓词为 `index >= 0 && isfinite(score)`。这不足以建立 QSFA 需要的契约：

```text
每个有效 owner-local index
    < 当前 query 的 owner-local 因果可见长度
    <= 当前请求的 owner-local resident 长度
并且 index // block_size < block_table.shape[1]
```

例如一个值为 `2147483647`、分数有限的构造候选，在原有谓词下会被保留。若未在后续意外被淘汰，它可导致局部/全局变换溢出，或者越出 137 列的块表。这个示例是 CPU 故障注入，不是事故输入恢复。CPU 回归确认原谓词接受它，新保护将其转为无效候选；不能据此声称复现了真实 page fault。

重计算使上述契约更值得保护：同一个物理输入地址下一轮可能从长请求换成短请求，或者批次从 32 变成 30/31。使用 capture 时的 Python 行映射或统一 max_model_len 做过滤，都不足以处理这种变化。

## 5 实现设计

新增 `bound_dcp_candidates` 及对应 Triton 内核，在 A5 原生 DCP QLI 返回后、任何排序或候选交换前执行。仅修改 Python/Triton 框架代码，不修改 C++ QSFA、QLI ABI、KV 分配器、scheduler、图管理器或环境变量。

设 query 行为 t，设备端累计边界为 c，global seq length 为 S，DCP 大小为 W、rank 为 r、交织粒度为 I：

1. 在 `c[1:]` 中对 t 做 upper_bound，得到当前请求 b。重复 endpoint 对应空请求，必须跳过。
2. b 不存在时该行是图 padding，直接输出 `(-1, -inf)`，不读取原生算子未初始化的候选。
3. 全局因果可见长度为 `V = max(S[b] - c[b+1] + t + 1, 0)`。
4. 局部可见长度为 `L = floor(V/(W*I))*I + clamp(V%(W*I)-r*I, 0, I)`。
5. 实际候选上界为 `U = min(L, local_seq_lens[b], block_table_cols * kv_cache_block_size)`。
6. 保留 `0 <= index < U && isfinite(score)` 的候选；其余索引/分数同时写成 `-1/-inf`。

长度与行边界均在设备上读取；只有固定 shape、stride 和 DCP 拓扑作为编译参数。helper 返回原来的 index/score 张量，不分配新候选缓冲区，不引入 `.item()`、D2H、host synchronize 或新通信操作。每个 program 独占一行的一段候选，原地写入没有跨 program 冲突。

BF16 分数暂时提升到 FP32 进行有限值判断，再写回 BF16。所有有限 BF16 值都可精确表示为 FP32，因此合法候选的比较分数不变；FP32 也可直接使用。负零与有限分数位模式在 CPU 检查中保持不变，真实设备上的 BF16/FP32 检查已加入待运行测试。

保护必须放在本地排序之前。若在 presorted pack 后把中间项改成 `-inf`，会破坏本地排序前提，影响融合 TopK 合并。现在后续原有排序自然将无效项放在末尾，owner-local compaction 也保留现有约定。

## 6 正确性结论及边界

在元数据正确且 QLI/QSFA 对同一请求采用一致局部坐标系的前提下：

- 合法候选及分数逐项不变，原有 TopK tie order 不变。
- 所有输出有效候选都属于本轮因果可见、resident 且可由当前块表宽度寻址的局部 token 范围。
- 全部无效或无本地 KV 的行，输出全 `-1/-inf`，沿用现有空候选语义。
- 长度缩短、空请求、行重排及 padding 变化通过设备内容更新生效，不需要重新捕获图。

这不是任意内存损坏的恢复方案，以下问题仍不受本 PR 保护：

1. QLI 自身读取了损坏的块表并先于 guard 出错。
2. 一个范围内的物理块号已经被释放并分配给另一个请求。
3. QLI 和 QSFA 的行映射或 local lengths 不一致；本 guard 使用 QLI 的元数据。
4. 候选索引在 guard/通信之后被破坏，或 QSFA 内部分核/搬运实现有 bug。
5. 正确候选已经丢失、分数已经损坏。过滤无法重建它们，attention 输出可能不正确。

尤其不能以“请求不再崩溃”作为精度通过条件。上线前必须验证原生输出是否违反契约，并与参考 attention/LSE 和最终模型输出比较。若真实数据触发过滤，应保留并分析异常输入，不能把静默丢弃候选当作根因闭环。

## 7 性能与兼容性分析

每个使用原生 A5 DCP QLI 的 indexer 层增加一次 Triton launch，网格为 `T × ceil(K/256)`。故障形状 T=120、K=2048 对应 960 个 program；每个 program 做一次请求边界二分与最多 256 个候选过滤。

仅 index/score 读写的理论流量约为 `2*T*K*(4+2)` 字节，即 BF16 下约 2.8125 MiB/层；另有元数据读取。FP32 分数约 3.75 MiB/层。此值是流量估算，不是时延测量。重复二分、非连续 stride、kernel launch 和 capture 内节点增加的影响，都需要 A5 实测。

本轮没有性能数据，不能宣称无性能回退。后续若开销不可接受，可将相同谓词融合进 QLI epilogue，或让现有排序入口接受已验证的每行长度；融合仍必须在 presorted 假设成立之前完成。

本 PR 的调用接入仅覆盖 A5 native DCP QLI。A3 的 FP32 normalization 和普通非 DCP 路径保持原状；通过已有 A3 CPU 契约回归只说明调用契约未被改坏，不代表 A3/A5 硬件正确性已经验证。

## 8 验证结果与未完成项

本轮资源使用：本机 CPU；没有启动服务、NPU 进程、设备测试或八机任务。

| 编号 | 检查 | 结果及证据含义 |
| --- | --- | --- |
| C1 | 新增 A5 CPU 回归 6 项 | 通过：执行生产 kernel 的 Python AST，使用带地址边界检查的 NumPy tl 模型，与枚举全局 token 归属的独立 oracle 比较 |
| C2 | 已有 A3 CPU 契约 5 项 | 通过：INT8/FP16 bridge、FP32 score contract、设备选择边界 |
| C3 | Ruff、格式、Python 语法、diff whitespace | 执行结果见配套 validation report |
| N1 | A5 Triton eager/ACL replay | 已提供单卡测试文件，未执行；12 个参数组合，每个组合覆盖多轮 30/31/32 变化 |
| N2 | 原生 QLI → guard → distributed TopK → QSFA | 未执行；需要 valid-only 与故障输入分别比较 |
| N3 | 多 rank 调度抢占与 KV 释放复用 | 未执行；单卡模拟 rank 不能替代 HCCL 和分布式生命周期验证 |
| P1 | A5 时延、显存、整模型吞吐 | 未执行 |
| F1 | 事故精确基线与输入 A/B | 未完成；事故 Ascend 提交与当步张量未取得 |

CPU 回归包含：T=128、K=513/2048、B=30/31/32、rank=0/3/7、I=1/128、真实空请求、padding、长转短、极大正索引、负 sentinel、NaN/Inf、独立 row/column stride、resident/表容量上界、空 batch、host 参数校验。固定元数据地址的内容更新是 CPU 模拟，不是 ACL replay 已通过。

单卡待运行用例：`tests/e2e/pull_request/one_card/aclgraph/test_a5_dcp_candidate_bounds.py`。它不加载模型、不启动分布式进程，测试真实 Triton 与 ACL replay；依然不能复现调度器或证明原 page fault 已修复。本轮遵守不占用 NPU 的要求，仅交付测试代码。

## 9 事故闭环所需最小观测

先从已有日志、dump 和停止服务的源码中取证。将来在独立获准设备上的最小复现，应以同一 iteration、layer 和 rank 对齐以下数据，不仅记录 tensor 指针：

- req_id 与请求槽位/本轮 batch 行映射，query_start_loc，global/local seq_lens。
- guard 前的 QLI indices/scores，跨 rank merge 后的 indices，QSFA 实际使用的块表。
- metadata tensor 与输入 tensor 的 shape、stride、data_ptr，捕获 descriptor。
- KV 块 allocate/free/transfer-complete 的顺序、owner 和 generation。
- QSFA 输入中的 FP8 类型、packed query、H=96、K=2048、block size、sparse mode。

应优先以设备端汇总异常计数和固定大小的首个异常样本，按层/step 限量保存；debug 阶段在受控同步点回收。不能在生产热路径每层 `.cpu()` 打印全部 indices，也不能在已经 device fault 后依赖继续读取 NPU 数据。该观测方案是后续诊断设计，本 PR 未实现采样器或自动 dump。

拿到真实输入后，将 eager/graph、原基线/候选、native96/padded128 分别比较。只有“原基线在合法调度序列下产生异常，候选阻断对应原因且 attention/LSE 与模型输出正确”才构成该事故的根因修复证据。

## 10 PR 审阅与合并条件

本 PR 适合作为候选边界加固草稿。审阅重点为 native A5 输出 shape、indexer cache 的 block size、global/local 元数据语义、排序前置位置、图捕获支持和热路径开销。

合并前需完成 N1、N2、N3、P1，并核对目标部署的实际源码；将原事故标记为已解决还需 F1。仓库对 NPU 相关改动要求硬件验证，本轮用户要求不占用八机 NPU，因此不把缺失项降格为通过。未请求合并或启用生产部署。

建议顺序：CPU/静态检查 → 独立单卡 eager/graph → 两 rank TopK 一致性 → 经授权的目标拓扑生命周期测试 → 小流量模型精度及性能对照。这里的步骤是待执行计划，不授权自动占用任何设备。

回滚以撤销本 PR 的框架调用和 helper 为单位，不更改 C++ 编译产物。回滚后重启 worker 并重新 capture，以免运行中的图继续保留旧节点。不能只热替换 Python 文件就宣称图已切换。

## 11 复现本轮 CPU 检查

在仓库根目录，使用安装了 NumPy 的 Python：

```bash
python -m unittest discover -s tests/ut/device -p test_a5_dcp_candidate_bounds.py -v
python -m unittest discover -s tests/ut/device -p 'test_a3_qli*py' -v
ruff check vllm_ascend/device/device_op.py vllm_ascend/ops/triton/sharded_indexer.py tests/ut/device/test_a5_dcp_candidate_bounds.py tests/e2e/pull_request/one_card/aclgraph/test_a5_dcp_candidate_bounds.py
git diff --check
```

这些 CPU 检查无需 torch、torch_npu 或 NPU runtime。NumPy 模型只验证算术及地址掩码，不替代 Triton 编译、设备执行、CANN 内存模型或并发正确性检查。
