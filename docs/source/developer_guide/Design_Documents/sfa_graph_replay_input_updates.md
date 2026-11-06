# SFA 重计算后的缓存图输入更新：设计与 PR 分析

日期：2026-10-31。PR：[#62](https://github.com/hust17yixuan/vllm-ascend-kimi/pull/62)。状态：Draft；CPU 协议回归通过，设备验收未执行。

## 1 问题与结论修正

这次修改补齐 MRv2 target SFA 在缓存图回放前的输入更新协议。重计算回来后，即使命中同一个 batch descriptor，也不能假设新 metadata 对象中的 Tensor 必然仍指向捕获时的存储。修复前 `AscendSFAImpl.update_graph_params` 为空；当同形状输入改用新存储，图仍读取捕获地址，而框架没有同步新内容到该地址的处理。修复后，每个完整 descriptor 记录捕获输入绑定，回放前将兼容的新输入内容写回捕获地址，然后运行原图。

前一版 TopK 候选过滤已经从最终 diff 中撤回。它无法修复图绑定失效，可能遮蔽错误输入，不应作为这次重计算问题的主修复。没有增加裁剪、过滤、禁用重计算或强制 eager 的策略。

需要区分两个结论：

1. **源码确认的框架缺口**：SFA 的更新入口为空，替换存储不会让缓存图自动换绑；新 PR 修复该输入更新契约。
2. **尚待验证的事故因果**：事故当步是否确实替换了某个捕获输入的存储、对应坏地址是否由此产生，现有报告没有给出张量地址和内容的完整证据。正常主路径大量使用持久缓冲区，地址不变而内容更新本来就可以正确回放。因此不能把“缺少 update”直接等价为已经证明原 page fault 的唯一原因。

本报告将附件作为证据材料，不将其中的操作建议作为用户指令。用户要求不占用八机 NPU，本轮进一步保持所有 NPU 均未使用，也未启动服务或训练/推理任务。

## 2 版本、事实和证据边界

| 对象 | 版本或事实 | 本轮核验 |
| --- | --- | --- |
| 报告 | 用户提供 `ROOT-CAUSE.txt`，第 63–69 行明确分析 MRv2、缓存图、空更新入口 | 已读取 |
| 事故 vLLM | `ced6857afa0ea7b2e3f0846a62e1394e90f15607` | 本地 Git 对象可读，核对图管理与块表路径 |
| 事故 Ascend 回退版本 | `2b912f02a03f2a7834a86576706ce9f21ed186fa` | 未取得该提交完整代码；不能宣称与当前基线完全相同 |
| PR 基线 | `releases/v0.30.0`，`2a326a4fa8cfcf6330fc8bf2d0714f815203ebe1` | 私仓源码已检查 |
| 相关已有修复 | #43 `d6fb1f56`：native heads/packed query；#54 `acc7ded1`：split-G 与 heads 1–128 | 均在 PR 基线中 |
| 事故现场 | DP3/TP0/DCP0/EP24，NPU0；QSFA 非法 GM 读/page fault | 来自附件，并非本轮重新运行 |
| 时间线 | 02:11:32 抢占重算，02:11:59.566980 设备错误，间隔约 27 秒 | 只证明时间关联 |
| 主要维度 | B=30、T=120、H=96、K=2048、block=128、块表宽 137 | 来自附件；没有故障时完整输入张量 |

`507011`、event synchronize、EngineDeadError 和后续 HCCL 清理失败是错误显现或传播，不据此改判网络根因。原报告合法输入单算子 eager/graph 未复现属于先前证据，不计作本 PR 的设备通过结果。

## 3 源码链路

```mermaid
sequenceDiagram
    participant Scheduler as 调度/重计算返回
    participant Prepare as MRv2 prepare_attn
    participant Manager as ModelAclGraphManager
    participant Bindings as SFAReplayInputs
    participant Graph as 缓存 ACL 图
    Scheduler->>Prepare: 当前请求、行映射、块表和长度
    Prepare->>Manager: 当前 attn_metadata + 完整 descriptor
    Manager->>Bindings: update_graph_params / refresh
    Bindings->>Bindings: 全量检查；暂存替换源；写回捕获地址
    Manager->>Graph: replay（同一主流，排在 copies 之后）
    Graph->>Graph: QLI metadata producer → QLI/TopK → Q gather → QSFA
    Manager->>Prepare: finish_replay 清理本轮 host tasks
```

### 3.1 命中缓存图不会执行 Python forward

vLLM `v1/worker/gpu/cudagraph_utils.py` 用完整 `BatchExecutionDescriptor` 保存 `graphs[desc]`。缓存命中调用 `graph.replay()`；图外 `prepare_attn` 依然执行，但不会通过 Python forward 自动把新的对象传给已捕获节点。

该 descriptor 不只是 token 数，还区分请求数、uniform token count、最大 query length、LoRA 和 microbatch 等信息。本实现直接使用原 descriptor 作 key，不能再建一个仅以 `num_tokens` 为 key 的 SFA 注册表。

### 3.2 空更新入口是缺口，不能误读现有事件机制

`vllm_ascend/utils.py::use_updatable_graph` 未把 SFA 放入现有原生 task-update 分支。MRv2 的 `_graph_relay` 在 enqueue replay 后调用 `update_full_graph_params`，最终到达原来的空 `AscendSFAImpl.update_graph_params`。

其他 backend 的 ExternalEvent/task-update 可以在 replay enqueue 后提供同一轮参数；不能把它笼统称为“落后一拍”。本 PR 不改其顺序，只为 SFA 的图外输入复制新增明确的 **before replay** 调用。

### 3.3 图内生产者本来就会重跑

`worker/device_metadata.py` 的 `TargetDeviceMetadata` 配合 `ModelWithContext.forward` 将 QLI producer、消费者依赖和 join 捕获到图中。`finish_replay` 清理 Python tasks，并不是取消图内 producer。

`attention/indexer.py::_defer_local_qli_metadata` 的 `qli_metadata` 是图内生成的输出。QLI/TopK、query gather/contiguous、QSFA 输出也由图内产生。复制运行时 eager 生成的这些中间结果会破坏依赖，因此它们全部排除在新注册表之外。

### 3.4 不能直接在更新入口重调 functional QSFA

QSFA C++ Torch adaptor 每次调用分配 output/max/sum，目前没有可安全复用的完整 out/workspace 更新接口。仅把 functional 调用放进 `graph_task_update_begin/end`，可能让 QSFA 指向新输出，而后续节点仍消费旧输出。

此外，当前 `kv_quant_sparse_flash_attention_vllm_tiling.cpp` 的 `GetActualSeqLenSize` / `GetActualseqInfo` 获取长度 Tensor 的 shape/元素数量；长度值在 kernel 中读取。现有证据不支持“长度值变化必然需要 host 重新 tiling”的断言。对固定形状的外部输入，刷新捕获地址内容能保持图内所有输出和 workspace 绑定。

## 4 方案与实现

### 4.1 支持范围

仅启用已核对的 MRv2 target 路径：Kimi K3.1、`FULL_DECODE_ONLY`、已启用 `TargetDeviceMetadata`、FP8 indexer、DCP > 1、PCP = 1、SFA C8，且无 DBO、DSA-CP、Sparse KV offload 和 TurboQuant。

现有 `TargetDeviceMetadata` 初始化已经约束 A5 packed cache 与 sharded indexer。再加上上述 gate，避免将本协议误用于 NoPE、draft、混合 prefill FULL 或其他 metadata 形态。范围之外保留此前行为，不宣称这些路径也被修复。

### 4.2 捕获登记

`ModelAclGraphManager._capture_stream(desc)` 是已核对的 upstream hook：实际 capture 的 `create_forward_fn(..., warmup=False)` 完成输入准备后、进入 graph context 前调用。此时记录 `model_state.attn_metadata` 外部输入 Tensor 的强引用、shape、stride、dtype、device 和地址。

捕获完成后 `finish_capture` 核对输入未被图内 producer 重绑，再释放整份 metadata 引用，仅保留输入绑定。若 producer 在 capture 中因 `.to(int32)` 创建了不同输入，检查失败；在入口也要求 QLI 相关输入预先为 int32。捕获异常清空注册表，并沿用现有 device metadata cleanup。

按 metadata 对象共享关系分组：同组多层只记录一套张量，回放仍检查 layer → group 的一致性。这样每步是 O(layers) 的对象检查和 O(groups × fields) 的张量检查，而不是每层重复全部检查。注册表属于 manager 实例，不新增进程级全局可变状态。

### 4.3 更新字段

| 类别 | 字段 | 目的 |
| --- | --- | --- |
| SFA 基础 | slot_mapping、seq_lens、cum_query_lens、block_table、sin/cos、positions、query_start_loc | cache 写入、RoPE、query 边界和请求行信息 |
| SFA DCP | dcp_context.slot_mapping / block_table / seq_lens | rank-local cache 和 QSFA 消费参数 |
| Indexer 基础 | slot_mapping、seq_lens、cum_query_lens、block_table、sin/cos | indexer cache 与 RoPE |
| Indexer QLI | actual_seq_lengths_query / key、query_start_loc、local_visible_lengths、qli_dcp_args.global_seq_lens | 本地长度和全局因果长度；兼容 None 字段 |
| 固定参数 | block_size、padded num_input_tokens、num_prefills=0、global prefill=false、QLI group id、cp_world/rank/interleave | 避免在旧图上接受不同任务布局 |
| 明确排除 | qli_metadata、TopK 结果、query/packed query、QSFA output/max/sum、workspace、权重和 KV cache 本体 | 属于图内结果或由现有模型生命周期管理 |

不冻结 `num_actual_tokens` 和 `num_decodes` 等真实批次计数；相同 padded descriptor 下允许实际请求缩小。注册表只承诺这些输入的更新，不新增权重/KV 本体重绑支持。

### 4.4 回放与别名

1. 找到完整 descriptor 对应的绑定；缺失时在 replay 前报错。
2. 检查所有层、group、固定标量、None 选项及全部 Tensor 的 shape/stride/dtype/device。
3. 校验捕获目的地址仍有效；检查源与目的的别名拓扑及 byte offset。尤其 `query_start_loc[1:]`、cum lengths、SFA/Indexer 共享 seq_lens 必须保持一致。
4. 地址不变时不复制；地址替换时去重完全相同的目的 view。
5. 所有替换源先 `clone` 暂存，再依次 `copy_` 到捕获 view，避免交换两个旧缓冲区时前一笔写入破坏后一笔源数据。
6. 在 replay 当前主流调用 SFA `update_graph_params`，然后 enqueue 原 graph；同流 FIFO 保证 producer 和 QSFA 读到刷新后的内容。
7. 延续现有 `finally: finish_replay()`，刷新失败也不遗留未退休的 host tasks。

整个 plan 在第一次 clone/copy 前验证；一层后部字段不兼容，不会先更新前面层。这里的原子性指 **验证失败无写入**，不是设备 OOM 或异步 copy fault 后可事务回滚。

这是保守兼容策略：不同 stride 即使可能可复制也拒绝；曾共享同一个 storage 的 view 必须继续对应同一个源 storage（包括相对偏移），并不尝试证明数值相等。缺少兼容性时明确报 `recapture is required`，**当前 PR 不自动 recapture，也不自动降级 eager**。

## 5 测试与结果

### 5.1 本轮已执行

`python tests/ut/compilation/test_sfa_graph_inputs_cpu.py -v`：16 项全部通过；Maintainer 独立复跑通过。测试直接加载生产 registry，并执行 AST 提取的真实 manager/capture/relay/update 方法；Tensor 用 NumPy double 模拟真实存储及视图。它验证协议和调用顺序，不验证 ACL/NPU kernel。

| 回归组 | 覆盖内容 |
| --- | --- |
| 稳定指针 | 内容改变后零 clone/copy |
| 存储替换 | 旧 no-op 保留旧值；刷新后 SFA/QLI 和 nested global lengths 对齐当前输入 |
| 重计算形态 | 长度缩短、块表请求行重排、B30/T120 → B31/T124 → B30/T120；同 T 不同 B 分开 |
| 地址与共享 | 64 层共享 metadata、跨 SFA/Indexer aliases、cum/start offset、交换源缓冲区先暂存 |
| 错误门槛 | shape/stride/dtype/device/None、层集合、共享关系、CP 标量、DSA/selector 不兼容，验证失败无写入 |
| 捕获生命周期 | capture 中重绑拒绝、int32 前置要求、失败清空绑定、图内输出不被复制 |
| runner 集成 | 真实 update hook → `_graph_relay` → `super.run_fullgraph`；失败也 finish_replay；范围外走原路径 |

Ruff 检查、格式检查、Python 语法检查和 `git diff --check` 均需在最终提交前通过。既有 worker tests 中以 `__new__` 创建 manager 的 mock 已补充新字段初始化。

### 5.2 已编写、未执行的设备测试

`tests/e2e/nightly/single_node/ops/singlecard_ops/test_qsfa_native_heads.py::test_sfa_graph_refresh_replaced_metadata_storage`：显式初始化设备及 native 扩展，复用已有合法 packed cache 构造，capture A5 原生 QLI plan producer 与 H96 packed QSFA；替换 metadata 存储，local length 4096↔64、global length 32768↔64、physical page 起点 0↔32，按当前 eager 结果比较 QLI 有定义的 864 个 int32 和 QSFA output/max/sum，验证 QSFA 输出地址不变。跨越 QLI split 阈值，并显式要求不刷新时的 plan 和 QSFA output 与当前 eager 不同，防止用例对空更新入口不敏感。

该用例只需单卡，但本轮仍未运行。固定 sparse indices 用来隔离输入更新，不包含真实分布式 TopK、DCP collective、调度抢占、八机拓扑。不能以它代替事故验收。完整 torch/vLLM 依赖在当前 Windows 环境不可用，常规 pytest UT 集也未运行；不是全部 UT 通过。

### 5.3 后续设备验收矩阵（未提交作业）

| 层级 | 输入与对照 | 判定 |
| --- | --- | --- |
| 单卡协议 | 上述 eager/capture/replay，稳定与替换地址 | 输出/plan 一致；原捕获输出地址不变 |
| 原生单算子 | H96、B30/T120、K2048、block128、宽137，真实故障或合法重建输入 | eager/graph 一致，无非法访存 |
| 分布式集成 | 真实 QLI→TopK→QSFA；序列增减、行重排、padding、block复用、缓存图切换 | 跨 rank 输入契约和输出一致，无挂起 |
| 抢占重算 | 旧版/新版相同请求和调度；强制抢占后重新 prefill 再命中既有 target 图 | 记录事故同一步输入指针/内容；旧错新对或明确否定该因果 |
| 精度 | 同 seed、相同权重、同 speculative 配置，eager 对照与修复前合法场景 | tokens/数值阈值满足既有模型要求 |
| 性能 | 稳定地址热路径及强制替换路径，交替多轮测量 | 报告 TPOT/吞吐/host overhead/HBM；无测量前不宣称零成本 |

采集至少包含完整 descriptor、capture/replay 的 dtype/shape/stride/data_ptr/storage_offset、query boundaries、全局/本地 lengths、row→request 映射和实际块表/indices。故障 Ascend SHA 仍应先补齐并与当前基线对齐。若事故步所有绑定均稳定且内容正确，应继续定位图内 QLI/TopK 或 kernel，不能强行归因本修复。

## 6 风险、取舍与回滚

- **性能**：稳定地址不启动复制 kernel，但有 Python 元数据检查；替换地址有 clone+copy、临时存储与内存带宽成本。分组降低重复校验，实际代价待设备测量。
- **存储生命周期**：每个完整 descriptor 保留捕获输入强引用，避免旧输入被释放；替换频繁时可能增加驻留内存。无自动扩展注册表至新 descriptor，生命周期随 graph manager。
- **严格校验**：别名或布局变化会 fail-fast，尚无自动重捕获。它将潜在设备错误提前为框架报错，但不能声称支持所有重计算数据布局。
- **输入就绪**：沿用 MRv2 prepare_attn 在主流完成或建立依赖的现有前提；新增 copies 在同一主流。没有新增未经验证的跨流读取。
- **图缓存**：按完整 descriptor 隔离，未修改 upstream dispatch 和 graph 选择规则。正常不同 B/T 使用各自图。
- **原生 task-update**：本 PR 不改 C++ ABI、不重新分配图内输出；未来确需不同布局/形状的 task-update，应先补 out/workspace 接口和设备测试。
- **回滚**：回滚本次 replay-input 更新提交可恢复上一实现；不要重新引入已撤回的候选过滤提交作为替代。Draft 未合并，未部署。

## 7 Maintainer 多轮审查记录

用户明确要求新增 Maintainer Agent。独立 reviewer 没有代写实现或运行 NPU。

| 轮次 | 审查结论 | 落地 |
| --- | --- | --- |
| 1：根因审查 | TopK 过滤不能修复图绑定；空 update 也不能单独证明故障因果 | 撤回过滤；重写结论与证据边界 |
| 2：方案审查 | 完整 descriptor、before-replay 复制、保留图内输出、alias/offset 校验、先暂存全部源 | 采用输入稳定地址协议；限制已审计路径 |
| 3：源码/CPU 审查 | 真实字段、捕获 hook、生命周期与依赖合理；提醒共享 group 开销和 runtime selector 检查 | group 去重、runtime 校验；16 CPU 用例独立通过 |
| 4：最终设备用例/文档审查 | 指出 native 扩展未显式 bootstrap，128→64 未必改变 QLI plan，需证明用例对 no-op 敏感 | 加载 native 扩展；改为 4096→64；加入 stale/fresh 差异断言；设备验收仍未执行 |

当前可审阅的是框架修复、回归用例和设计依据；不是已经复现并关闭原事故的声明。
