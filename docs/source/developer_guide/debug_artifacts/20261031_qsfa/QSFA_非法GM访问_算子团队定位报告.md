# KvQuantSparseFlashAttentionVllm 非法 GM 访问定位报告

日期：2026-10-31  
用途：提交算子团队进行源码、寻址边界和故障输入联合定位。  
状态：故障指令已定位；寻址路径的边界防护缺口已确认；DCP 块表容量不足的候选机制已完成 CPU 验证；事故根因尚未完成现场输入闭环。

## 1. 结论摘要

本次故障发生在 `KvQuantSparseFlashAttentionVllm` 的 KV 数据读取路径。AIV core 64 在校正后的 PC `0x42cac` 执行 GM→UB 搬运时，触发非法 GM 访问和设备 page fault。根据故障二进制的控制流，该位置对应 `CopyInKvSparse` 中第一次调用 `CopyInSingleKv`，读取的是 `keyOffset0` 对应的 KV 记录。

**算子侧已确认的风险点是：从 sparse token index 到 block table、再到 KV 地址的寻址路径，没有验证正索引上界、块表列上界和物理块号上界。** 上游一旦产生超出容量的正索引，或块表包含错误的正块号，该路径可能继续构造地址并执行搬运。

**当前最具体的候选触发原因是 DCP interleave 与块表容量计算不一致。** 故障 kernel 的块大小为 128、块表每行 137 列，覆盖 17,536 个本地 token。若事故运行时 `DCP=8、interleave=768`，DCP0 在全局长度 135,809 时已经需要第 138 列。已有现场记录中的 `135807 + 4 = 135811` 与该边界吻合。

需要严格区分三个层次：

| 层次 | 当前结论 | 证据等级 |
|---|---|---|
| 直接故障原因 | 第一条单 KV 搬运访问非法 GM 地址，触发 page fault | plog 与反汇编已确认 |
| 算子侧防护缺口 | 所检查的寻址路径仅排除负索引/负偏移，没有阻止正索引、块表列号和物理块号越界 | 故障版本源码已确认 |
| 上游候选触发机制 | DCP 分段分配使本地长度大于按平均分片估计的容量，合法 token 也可能超出 137 列块表 | 给定配置下已通过 CPU 验证；是否实际触发本次事故仍待对证 |

**本报告不将“缺少边界检查”直接等同于“算子自行生成了错误索引”，也不将容量推演等同于已恢复事故输入。** 正索引及物理块号的合法性可能属于调用方契约；需要算子与框架团队明确契约，并确定检查、错误报告和容量修复分别放在哪一层。

## 2. 故障环境与版本

| 项目 | 信息 | 来源 |
|---|---|---|
| 节点/容器 | 232 / `k31_test_1030_ops` | 原始报告及本轮只读取证 |
| 故障 worker | DP3 / TP0 / DCP0 / EP24，PID 170284，NPU0 | 原始故障报告 |
| 失败设备核 | AIV physical core 64 | plog |
| 服务并行配置 | TP8 / DCP8 / DP4 | 原始故障报告 |
| 推理模式 | DSpark3，`FULL_DECODE_ONLY`，FP8 KV | 原始故障报告 |
| 最大模型长度 | 140000 | 原始故障报告 |
| vLLM | `ced6857afa0ea7b2e3f0846a62e1394e90f15607` | 原始报告；按该提交提取源码 |
| vLLM-Ascend | `2b912f02a03f2a7834a86576706ce9f21ed186fa` | 原始报告及故障源码目录 HEAD |
| graph / kernel task | `model_id=46`，kernel stream 533，task 1301 | plog |
| 首条任务错误时间 | 2026-10-30 18:11:59.566980 UTC，即北京时间 2026-10-31 02:11:59.566980 | plog |

故障源码目录：

```text
/home/z00955625/k31_1030_ops/src/vllm-ascend-pr40-rollback-2b912f02a
```

故障 kernel：

```text
KvQuantSparseFlashAttentionVllm_864730273c710e2b0c30576585c0e682_17542
```

附件 `host.o` 与故障容器保留文件的 SHA256 完全一致：

```text
3de9710e5bd7e6ac0b9e74af61dc005432f990d39e449c85b445045d8ab78892
```

虽然文件名为 `host.o`，文件中包含 `elf64-hiipu` 的 `mix_aiv` 设备代码。本次反汇编使用容器已有的 `llvm-objdump`。源码映射依据控制流和地址计算，不是依据源码行调试信息。

## 3. 原始错误及故障指令

### 3.1 plog 关键证据

以下行号均指本报告配套保存的 `fault-plog.log`。

| 位置 | 证据 | 含义 |
|---|---|---|
| L198 | `fault_va=0x8db56e74e000` | 设备报告的非法访问地址 |
| L198 | `valid_range_start=0x40dfc0000000`，`valid_range_size=2097152` | runtime 同时报告的关联范围；不能视为完整 KV tensor 范围 |
| L218–219 | kernel 参数及内联 tiling 数值 | 用于确认基址和解析调用几何 |
| L755–758 | core64，`MTE_ERROR_T0_0=0x80000000` | 搬运模块错误状态 |
| L759–761 | `fixedPCOffset=0x42cac`，`mix_aiv+0x3fac` | 校正后的故障指令位置 |

`507011`、event synchronize 失败、图执行失败和后续清理异常，是故障的传播或显现位置。仅凭这些后续报错，不能把最初问题归因于同步函数或跨机网络。

### 3.2 反汇编对应关系

`fault-disassembly.txt` 中的关键指令：

```asm
42c60: MOV_OUT_TO_UB_ALIGN_V2.b8 [X0], [X5], X3, X4
       ; 两条 KV 合并搬运分支

42c74: ADD.s64 X5, X25, X10
       ; 第一条单 KV 分支：基址加 keyOffset0 对应偏移

42cac: MOV_OUT_TO_UB_ALIGN_V2.b8 [X4], [X5], X6, X0
       ; 本次故障指令：第一次 CopyInSingleKv

42d04: MOV_OUT_TO_UB_ALIGN_V2.b8 [X4], [X5], X6, X0
       ; 第二次 CopyInSingleKv
```

这将直接故障位置缩小到了**第一条单 KV 读取**。因此，“两条 KV 合并搬运使用了错误 srcStride，直接导致本条指令访问失败”的优先级降低。

但进入单条分支不代表输入地址正确：两个错误偏移之差很大，本身就可能触发合并路径的回退条件。应优先向前检查 `keyOffset0` 的生成过程。

## 4. 故障调用的 tiling 参数

根据 `fault-tiling.h` 中结构字段的类型与对齐，解析 plog 内联参数，结果如下。解析过程保存在 `verify_bounds.py`。

| 字段 | 值 | 定位意义 |
|---|---:|---|
| `batchSize` | 30 | kernel 处理的 batch 数 |
| `qSeqSize` | 120 | query 总长度参数 |
| `seqSize` | 17536 | tiling 中的序列容量/形状参数 |
| `blockSize` | 128 | kernel 每块 token 数 |
| `maxBlockNumPerBatch` | 137 | kernel 按此值计算块表行偏移 |
| `actualLenDimsQ` | 30 | query 实际长度数组维度参数 |
| `actualLenDimsKV` | 30 | KV 实际长度数组维度参数 |
| `nNumOfQInOneGroup` | 96 | query head 数 |
| `sparseMode` | 0 | 本次 sparse 模式 |
| `sparseBlockSize` | 1 | 稀疏粒度 |
| `sparseBlockCount` | 2048 | top-k 槽数 |
| `dSizeVInput` | 656 | 本例每 token 的输入 KV 记录宽度 |
| `returnSoftmaxLse` | 1 | 返回相关统计量 |

`seqSize=17536` 不能视为当步每个请求的真实 KV 长度。`batchSize=30、qSeqSize=120` 与每请求 4-token verify 的场景相符，但不单独证明故障步所有请求的 query length 都是 4，也不能恢复请求到 batch 行的映射。

## 5. KV 地址如何计算

### 5.1 源码路径

仓库中的关键文件：

```text
csrc/attention/kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/
    kv_quant_sparse_flash_attention_vllm_service_vector_mla.h
```

本地证据副本为 `fault-vector-source.h`。

| 函数 | 证据副本位置 | 作用 |
|---|---|---|
| `GetRealCmpS2Idx` | L167 起 | 从 sparse indices 读取候选 token，叠加 `s2StartIdx` |
| `GetkeyOffset` | L195 起 | 将 token 映射到块表列，再计算 KV 偏移 |
| `CopyInSingleKv` | L219 起；L240 搬运 | 单条 KV 从 GM 搬入 UB |
| `CopyInKvSparse` | L243 起 | 计算两个偏移，选择合并或单条搬运 |

### 5.2 寻址公式

对本次 TND、paged KV、单字节 KV 元素场景，核心逻辑可写为：

```text
qPrefix = batch == 0 ? 0 : cuSeqlensQ[batch - 1]
topkRow = qPrefix + s1oIdx

s = sparseIndices[topkRow * 2048 + k] + s2StartIdx

column      = s // 128
withinBlock = s % 128
blockId     = blockTable[batch * 137 + column]

offsetBytes = (blockId * 128 + withinBlock) * 656
sourceAddr  = keyBase + offsetBytes
```

对应的源码核心表达式：

```cpp
if (s2Idx < 0) {
    return -1;
}
int64_t blkTableIdx = s2Idx / blockSize;
int64_t blkTableOffset = s2Idx % blockSize;
realkeyOffset = blockTableGm.GetValue(
    runInfo.boIdx * maxBlockNumPerBatch + blkTableIdx) *
    static_cast<int64_t>(blockSize) * constInfo.dSizeVInput +
    blkTableOffset * constInfo.dSizeVInput;
```

后续搬运：

```cpp
DataCopyPad(
    kvInUb[startRow * dVTemplateTypeInput],
    keyGm[keyOffset], intriParams, padParams);
```

本例 GM 中读取一条 656 字节记录，UB 行距为 672 字节。两个数值不同属于布局处理，不能直接把 672 当作 GM 记录宽度来反推地址。

### 5.3 当前路径检查了什么、没有检查什么

| 检查位置 | 已有检查 | 缺失的边界保护 |
|---|---|---|
| `GetRealCmpS2Idx` | top-k 槽位是否超出 `sparseBlockCount`，以及部分循环边界 | 读出的正 token index 是否超过本请求有效本地长度 |
| `GetkeyOffset` | `s2Idx < 0` 时返回 | `column < maxBlockNumPerBatch`；物理块号是否有效 |
| `CopyInSingleKv` | `keyOffset < 0` 时返回 | 完整源访问区间是否属于 KV 分配 |

需由团队明确以下契约：有效 token 上界由谁保证、padding sentinel 的语义、`s2StartIdx` 的坐标系、每行有效块数、物理块号范围，以及发生契约违例时如何定位和报告。

## 6. 候选根因：DCP 本地长度与块表容量不一致

### 6.1 现有容量公式

`fault-dcp-utils.py:L37–54`，对应框架 `sfa_dcp_utils.py`：

```python
max_local_cols = (
    cdiv(max_model_len, physical_block_size * dcp_size)
    * blocks_per_physical_block
)
local_cols = min(block_table.shape[1], max_local_cols)
local_table = block_table[:num_reqs, :local_cols]
```

vLLM `AttentionSpec.max_num_blocks_per_req` 也采用：

```python
return cdiv(max_len, self.block_size * kv_shard_count)
```

对应证据：`fault-kv-cache-interface.py:L532–535`。

两处公式都没有 interleave 参数。它们不能普遍保证：在 rank 间按 interleave 分段分配后，每个 rank 的最长本地序列都能放入表中。

在假设物理页也是 128、每物理页对应一个 kernel 块时：

```text
ceil(140000 / (128 * 8)) = 137 列
137 * 128 = 17536 个本地 token
```

**物理页大小尚须对证。** kernel `blockSize=128` 不自动说明框架 physical block size 也是 128；若存在页拆分，必须同时检查 `physical_block_size`、`blocks_per_physical_block`、上游实际行宽和切片上限。现场能够直接确认的是 kernel 最终按 137 列寻址。

### 6.2 正确的 DCP 本地长度

故障版本 vLLM 的 `get_dcp_local_seq_lens` 使用分段分配公式。令全局长度为 `L`、DCP 数为 `D`、interleave 为 `I`、rank 为 `r`：

```text
localLen(L, r) = floor(L / (D * I)) * I
              + clamp(L % (D * I) - r * I, 0, I)
```

对应证据：`fault-vllm-utils.py:L1094–1137`。

当 `D=8、I=768` 时，一个完整分配周期包含 6144 个全局 token，各 rank 每周期得到 768 个。最后一个未完成周期的 token 不会平均分给 8 个 rank，而是先填充较前的 rank。

### 6.3 与故障长度相符的边界

| 全局长度 L | DCP0 本地长度 | 128-token 块所需列数 | 对 137 列表的状态 |
|---:|---:|---:|---|
| 135807 | 17535 | 137 | 可覆盖 |
| 135808 | 17536 | 137 | 刚好放满 |
| 135809 | 17537 | 138 | 容量不足 |
| 135811 | 17539 | 138 | 容量不足 |
| 140000 | 17664 | 138 | 容量不足 |

第一个无法由 137 列表覆盖的合法全局 token 下标为 `135808`：

```text
globalTokenIndex = 135808
ownerRank       = 0
localTokenIndex = 17536
column          = 17536 // 128 = 137
合法列下标       = 0 ... 136
```

已有现场记录中的 `135807 + 4 = 135811` 跨过这一边界，但必须补齐以下条件，才能将它与事故关联：最终运行时 interleave 确实为 768；该请求属于故障调用；实际 top-k 选中超出块表容量的 token，或更早的写表操作已经因容量不足越界。

**跨过长度边界不代表 sparse attention 必然读取尾部 token。** 本报告没有恢复故障 top-k，也没有将上述数学示例认定为现场实际索引。

### 6.4 CPU 验证结果

已执行 `verify_bounds.py`：

- 逐个枚举长度 `0…140000`，共 140001 个前缀。
- 独立按每个 token 的所属 rank 累计长度，与公式逐项比对，共 1120008 次 rank 长度检查。
- 从故障源码 AST 提取并执行原有容量 helper，确认在 `physical block=128` 的示例中返回 137。
- 验证本地索引 17536 对应列 137，以及跨行的线性下标关系。

结果全部通过。这里验证的是容量算术与源码 helper，**不是 NPU page fault 复现**。

对照值进一步说明最终运行配置的重要性：

| interleave | L=140000 时最大 rank 本地长度 | 128-token 块所需列数 |
|---:|---:|---:|
| 1 | 17500 | 137 |
| 128 | 17536 | 137 |
| 768 | 17664 | 138 |
| 1536 | 18432 | 144 |

不能将 CLI 中的 interleave 自动视为框架最终使用值。

## 7. 越界如何传播为非法 KV 地址

候选故障链如下，其中前半段尚待故障输入确认：

```text
DCP 某 rank 的真实本地长度超过块表覆盖能力
    ↓
top-k 选中超出行宽但可能仍属于有效序列的本地 token
    ↓
GetkeyOffset 未检查 column 上界
    ↓
blockTable[batch * 137 + column] 读取其他行或逻辑表之外的内容
    ↓
读取结果被当成物理块号，放大为 KV 字节偏移
    ↓
CopyInSingleKv 执行 GM 读取
    ↓
非法地址触发 page fault（本次最后一步已确认）
```

### 7.1 行越界不一定立即 page fault

对于 kernel 的逻辑 `[30,137]` 表：

```text
batch=28, column=137 → 28*137+137 = 29*137
                      命中下一行第一列

batch=29, column=137 → 29*137+137 = 30*137
                      超出逻辑30行的范围
```

第一种情况可能读到另一个请求的合法块号，造成静默 KV 错读。第二种情况可能读到预分配 padding 行、历史内容或其他存储。

不能将“越过最后一个逻辑行”直接写成“越过底层分配”：底层可能有更多行或额外容量。也不能将日志中最后一个请求自动对应到 `batch=29`。

还需检查写表端：当 `num_blocks` 超过行宽时，gather/update 可能先跨行写入，导致后续在合法列内也读到错误块号。仅给读取端加保护不足以证明上游存储未被破坏。

### 7.2 故障地址跨度

plog 中的 KV 基址为 `0x402ab7e00000`，故障地址为 `0x8db56e74e000`：

```text
地址差       = 85258164035584 bytes
             ≈ 77.5418484733 TiB
每 kernel 块 = 128 * 656 = 83968 bytes
量级换算     ≈ 1015364948 个块，余 81920 bytes
```

若基址和寻址参数可信，该跨度更支持错误块号、基址/偏移数据损坏等原因，普通有效 KV 块被释放后重新分配给另一请求，不足以单独解释该地址跨度。

这不是现场物理块号的恢复：`fault_va` 不一定等于搬运起始地址，而且没有通用寄存器现场值。plog 中的 `SU_ERR_INFO`、`MTE_ERR_INFO` 属于错误状态寄存器，不能直接当成 `X5/X10/X25` 使用。

## 8. 其他假设如何判断

| 假设 | 当前判断 | 下一步区分方式 |
|---|---|---|
| DCP 本地容量不足 | 最具体的候选机制，与给定长度边界吻合 | 核对最终 interleave、表容量、当步 index/column |
| top-k 候选本身超过真实本地长度 | 可能，尚无现场值证明 | 同一步比较 `s` 与 `localSeqLen` |
| block table 行映射不一致 | 可能 | 对齐 query、cuSeqlensQ、top-k、seqLen、块表的请求标识 |
| 表内物理块号错误或数据被破坏 | 与巨大地址跨度相容 | 比较块号与 KV 实际块数、有效列数及写入记录 |
| 图重放使用错误绑定或旧内容 | 尚不能定责 | 检查捕获/回放地址、shape、stride与内容更新依赖 |
| 两条合并搬运 stride 直接出错 | 本次 PC 位于单条分支，优先级降低 | 检查回退分支之前的两个偏移 |
| 网络或 HCCL 是最初原因 | 当前直接证据指向 QSFA 非法 GM 读 | 不能仅依据后续错误名称改判网络根因 |

固定图指针不自动等于旧 tensor 内容；内容可以原位更新。`update_graph_params` 为空也不单独构成完整因果证明。反过来，若实际容量仍是 137 列，单纯将新内容刷新进同一缓冲区，也无法消除容量缺口。

## 9. 提交算子团队的最小定位请求

### 9.1 请优先确认的源码行为

1. 确认该模板、该 sparseMode 下 `GetkeyOffset` 的正索引范围依赖哪些调用方契约，前置路径是否还有本报告未覆盖的值域保证。
2. 确认 `s2StartIdx` 的实际取值与坐标系，特别是 DCP 本地索引是否已经完成重映射。
3. 确认 `blockTableGm` 的行步长是否始终等于 `maxBlockNumPerBatch`，以及接口如何处理非连续 view。
4. 确认 kernel 是否能获取每行有效块数及 KV 物理块数；不能获取时，确定 host 接口或调试 tiling 的补充方式。
5. 确认如何在不继续执行非法 GM 访问的情况下记录首个异常，而不因静默丢弃候选导致错误结果被掩盖。

### 9.2 建议捕获的首个异常记录

以下是建议字段，不是已经取得的现场数据：

```text
step / layer / rank / graph-cache-key
request-id / batch-row / query-row / topk-slot
raw-sparse-index / s2StartIdx / effective-local-token-index
local-seq-len / block-size / max-block-cols / row-valid-blocks
block-table-linear-index / physical-block-id / kv-num-blocks
key-base / computed-byte-offset / copy-byte-count
tensor-shape / stride / data-ptr / storage-capacity
```

建议在**第一次越界读取块表之前**判断并记录；若列号已越界，不应为了调试继续读出所谓 `physical-block-id`，该字段应标记为未读取。

记录限制为首个或少量失败项，避免逐 token 打印掩盖首错。定位版可使用有界错误缓冲区及明确错误标记，具体实现由算子团队根据平台能力确定。

### 9.3 根据记录分流

| 观察结果 | 定位方向 |
|---|---|
| `s >= localSeqLen` | 上游候选值、索引坐标系或请求行映射错误 |
| `s < localSeqLen`，但 `s // blockSize >= maxBlockCols` | 有效 token 与块表容量不匹配，优先确认 DCP 容量计算 |
| 列号在行宽内，但超过该请求已分配/有效列数 | seqLen、块分配或表更新不一致 |
| 有效列内的块号超出 KV 物理块数 | 表内容错误、未初始化/历史值或更早写越界 |
| 块号、列号均合法，但访问区间仍不合法 | 基址、布局、dtype、字节步长、生命周期或算术问题 |
| 同一输入 eager 正常、graph 异常 | 进一步检查绑定、更新依赖及执行生命周期 |

## 10. 建议验证矩阵

下表是待执行计划，不代表已经完成 NPU 验证。非法输入测试应在隔离的算子调试环境执行，并优先使用带边界检查的定位版本。

| 用例 | 关键输入 | 目的与预期 |
|---|---|---|
| 边界内 | 本地 token 17535，137 列 | 访问列136，验证边界内寻址 |
| 容量不足 | 本地长度17537，token17536，137 列 | 应在读块表前报告列137越界 |
| 容量修正 | 同一 token，138 列，新增列为有效分配块 | 验证合法尾部 token 不被误过滤 |
| 非末行越界 | batch28，列137，逻辑30×137 | 检测跨请求错读，不能只依赖page fault |
| 末行越界 | batch29，列137，同时记录storage容量 | 区分逻辑越界与底层分配越界 |
| 块号越界 | 有效列内置入 `blockId >= kvNumBlocks` | 应在KV读取前报告非法块号 |
| 无效候选 | 使用接口约定的无效索引值 | 验证无效候选语义及与s2StartIdx的组合 |
| 配置对照 | interleave=128/768/1536 | 验证容量按最终配置计算 |
| 图更新 | 固定合法缓冲区，改变indices与块表内容 | 对比eager/replay结果与输入版本 |
| 集成回归 | 长上下文、DSpark3、DCP8、抢占/重计算 | 验证跨模块请求映射和块生命周期 |

模拟输入可证明某条缺陷路径可达，不能替代事故输入恢复。原事故闭环仍应使用同一步输入或相同触发条件的稳定复现。

## 11. 修复建议与验收条件

### 11.1 框架容量修复

按最终运行时 DCP/interleave，先计算最大 rank 本地长度，再按真实物理页向上取整并展开为 kernel 块列：

```text
maxLocalLen = max_r localLen(maxSupportedLength, r)
physicalCols = ceil(maxLocalLen / physicalBlockSize)
kernelCols = physicalCols * blocksPerPhysicalBlock
```

`maxSupportedLength` 必须遵守服务对 speculative/lookahead token 的实际容量约定，不能只在某个 helper 中硬编码加一列。

同时核对 worker 块表存储、gather 输出、SFA 本地切片、replicated-view 缓存、scheduler 分配块数和图捕获 shape/stride。本文 `128/768/8/140000` 的示例需要 138 个 kernel 块列。

### 11.2 算子边界诊断与防护

在读取块表前校验有效 token 与列号，在读取 KV 前校验块号及访问区间。接口无法提供全部范围时，应先补齐定位版必需的元数据和调用方契约，再评估生产检查的实现和开销。

不建议仅把合法长序列尾部截断或置为无效候选来隐藏容量错误。需要同时保证“不非法访问”和“有效候选仍参与正确计算”。

### 11.3 验收条件

- 取得首个非法访问之前的完整索引→列号→块号→地址证据，能区分上游契约违例与内部寻址错误。
- 容量修复覆盖不同 interleave、物理页/kernel 块组合及长度边界。
- 用合法新增列完成尾部 token 的 attention/LSE 参考校验。
- 在非法输入定位用例中，错误应被准确报告，不能先跨行读写后再发现。
- eager 与 graph 路径均验证；端到端长上下文及抢占重计算回归通过。

## 12. 证据文件、复核方式与限制

### 12.1 文件清单

以下文件名用于交接定位；如需团队独立复核，应连同相应证据文件提供。

| 文件 | 用途 |
|---|---|
| 原始 `KvQuantSparseFlashAttentionVllm_..._17542_host.o` | 与现场哈希一致的故障二进制 |
| `fault-plog.log` | 原始故障plog，含PC、地址、参数及内联tiling |
| `fault-disassembly.txt` | 故障指令附近反汇编 |
| `fault-vector-source.h` | 故障版本arch35向量服务源码 |
| `fault-kernel.cpp` | kernel参数定义 |
| `fault-adaptor.h` | PyTorch adaptor调用入口 |
| `fault-tiling.h` | tiling结构定义 |
| `fault-dcp-utils.py`、`fault-sfa-cp.py` | SFA本地块表容量及构造路径 |
| `fault-vllm-utils.py` | DCP本地长度计算 |
| `fault-kv-cache-interface.py`、`fault-vllm-block-table.py` | 上游容量及块表操作 |
| `verify_bounds.py` | CPU边界与参数解析复核脚本 |
| `boundary-results.json` | 验证结果和证据文件SHA256 |

CPU复核不依赖torch，也不提交设备任务。在脚本所在目录执行：

```bash
python verify_bounds.py
```

### 12.2 不能据此宣称的结论

- 没有获得事故当步的完整 sparse indices、block table、请求行映射和通用寄存器快照。
- 没有证明最终运行时 interleave 必然等于配置线索中的768。
- 没有证明故障时实际访问的 token 就是17536，也没有恢复真实错误物理块号。
- 没有证明最后一行逻辑越界一定越过底层分配。
- 没有把抢占/重计算的时间关联认定为因果证明。
- 本轮没有进行NPU复现、部署修改或修复后的设备验证。

当前容器中的 `output.log` 已被后续启动覆盖，不能替代 PID170284 的事故日志。`135807 + 4` 来自已有现场记录，本轮未重新取得原始日志对证；当前启动脚本也不能证明事故进程的最终运行配置。

**建议本问题以“QSFA 第一条单 KV 搬运非法 GM 访问；优先排查 DCP 块表容量与正索引边界契约”进入算子团队定位，而不是以“某个非法 index 已被确认”为前提定责。**
