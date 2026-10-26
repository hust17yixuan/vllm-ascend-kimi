# Kimi K3.1 A5 SFA：PROLOG_V3 框架接入与算子需求

本改动使能的是 `PreprocessType.PROLOG_V3`，即
`torch_npu.npu_mla_prolog_v3`，不是旧的 `_C_ascend.mla_preprocess`。
基于合并 PR #4 后的 `releases/v0.30.0@635d196`。

## 本 PR 实现范围

新增并行路由限定为 **A5、MXFP8 动态量化投影、FP8 E4M3 packed 主 KV cache**。
沿用已有非零 shared-K 维度、量化 indexer query 和非 chunked Q 投影条件。
K3.1 是 NoPE，但保留64维 shared-K/tail 投影；本 PR 沿用 `cos=1,sin=0` 的兼容形式。
INT8、BF16 cache、TurboQuant、`qk_rope_head_dim=0` 等未满足这些条件的并行路径保持原路由。
普通非 CP 路径的既有 V3 路由不变。没有新增环境变量，也没有新增 NPU 算子。

| 场景 | 本 PR 的框架形式 |
| --- | --- |
| DCP decode，包括 graph padding / speculative query 行 | V3 写完整当前 KV；使用原来的本 rank owner slots scatter 到历史；在 indexer 前启动 Q gather |
| DCP prefill / mixed，sharded indexer | 同上；沿用候选交换、Q gather、local sparse indices 与 LSE 归并 |
| DCP prefill / mixed，replicated indexer | 完成主 KV 写入后，恢复已有 compact history-KV gather |
| PCP prefill / mixed | V3 先生成完整本地当前 KV；沿用 `_gather_prefill_cache_inputs` 的 token/slot 顺序，再写历史 |
| PCP replicated decode | 当前行直接 scatter；保持原来不交换当前 KV 的行为 |
| PCP sharded decode | 沿用 PCP 的当前 KV gather，replicated-token 前缀长度为 0 |
| DSA-CP | 在 V3 之前完成 TP token 分片；Q 留在本地；完整当前 KV 经 TP gather 后写历史；保留 full O-proj 权重调度 |
| PCP+DCP / DSA-CP+DCP | 通过现有组合类的 cooperative `super()` 先执行 token 交换，再使用 DCP 物理 slots 写入；不使用 indexer 的 replicated slots |

上述是代码接入范围，**不是已经通过 NPU 系统验收的场景清单**。
组合配置仍受框架原有 metadata、拓扑与模型支持范围约束。

## 本次工作负载的形状

```text
hidden:               BF16 [8,7168]
q_c:                  1536维
主 MLA Q heads:       TP8下每rank 12，DCP gather后96
DSA-CP Q heads:       当前token分片使用完整heads（该模型96）
Q 主分支 / tail:      128 / 64；吸收W_UK后主分支为512；tail不做位置旋转
KV latent:            512
indexer Q:            FP8 [8,32,128]
main KV cache:        FP8容器 [blocks,128,1,656]
每token packed bytes: 512B FP8 latent + 128B BF16 shared-K + 16B FP32 scales
```

### NoPE 与64维 tail 不是互斥条件

用户提供的 K3.1 配置为 `mla_use_nope=true`、`qk_rope_head_dim=64`、
`dsa_config.index_rope_dim=0`。参考 DSA 实现直接把64维 `key_tail` 拼到展开后的 K，
不调用位置旋转；Q的对应64维同样保留。它们是参与打分的内容投影，并非无用占位。

当前 SFA metadata 的 `use_rope=False` 使 `get_cos_and_sin_mla` 返回恒定的
`cos=1,sin=0`。Native 路径仍按非零维度分别调用 K/Q 的 `rope_single`，所以
prof 出现两次恒等 `RotaryPositionEmbedding`；这不能证明模型在使用位置编码。
V3 接收同样的恒等参数。SFA 的 `query_rope/key_rope/rope_head_dim` 表示分支及布局，
SFA本身没有接收sin/cos来执行旋转。

吸收W_UK后的打分仍包含 `dot(q_absorbed_512, c_512) + dot(q_tail_64, k_tail_64)`。
不能通过把64改成0、丢弃tail、或把这两个张量置零来优化；这些操作会改变模型。
代码中部分 `nope` 判定专指 `qk_rope_head_dim==0`，与模型的 `mla_use_nope` 含义不同。

V3 参数沿用 `weight_quant_mode=3`、`kv_cache_quant_mode=3`、
`query_quant_mode=0`、`ckvkr_repo_mode=1`、`quant_scale_repo_mode=1`、
`tile_size=128`，并使用现有 NZ/E8M0 权重准备。

`query_norm_flag=True` 时，现有 SFA wrapper 返回
`(q_c_fp8 [T,1536], q_c_scale E8M0 [T,48])`；现有 indexer tuple 分支
直接将它送入 `wq_b` 的量化 MatMul，避免重新量化同一份 q_c。
Indexer 后面的 Hadamard128 与 FP8 query 量化仍需执行。

当前公开 V3 文档写明 `N=1…128`，覆盖12和96 heads；本 PR 不补到16或128。
部署二进制必须用这些真实 shape 验收。
SFA 消费端的96→128 padding 是独立限制，本 PR 没有改它。

## 当前的临时框架方案

```text
metadata builder，初始化时：
  一个cache group共享 packed current-KV workspace
  一个连续INT64 slots缓冲 [0,1,...,capacity-1]
  两者注册为attention模块的non-persistent buffer

每层：
  当前hidden → 必要的CP token准备 → DynamicMxQuant → PROLOG_V3
    ├─ Q、q_c/scale：保留全部有效query
    └─ packed current-KV：V3只看到非负连续slots
          ├─ DCP：直接使用当前行
          ├─ PCP：沿用PCP当前KV gather
          └─ DSA-CP：TP all-gather当前KV
              → 原有scatter，使用原来的owner/padding slots
              → 真实历史cache
  → 启动/保留Q或历史KV的通信 → indexer → KV写完成notify → attention
```

workspace 只容纳当前输入容量，不复制整份历史。
容量覆盖 `max_num_batched_tokens` 和 graph capture sizes，并按128-token页对齐。
同组顺序执行的层共享缓冲；没有 forward 内的 `arange`、动态布尔筛选、
`.item()` 或按有效行数改变 shape 的 compaction。
缓冲由模型模块持有，使 graph capture 地址和现有 sleep/wake buffer 备份机制一致。

在新增 A5 路径中，PCP/DSA-CP 的通信直接消费完整当前 KV 的 byte view。
不会先从 owner-masked 历史 cache 读回当前 KV，也不量化传输数据第二次。
原来的非本次范围 PCP V3 路径仍保留其 `copy_pcp_kv_cache` 方式。

### 为什么不能直接传 -1 给现有 V3

以一个 DCP rank 为例：

```text
token         A       B       C       graph padding
query有效     1       1       1       0
history slot -1      -1      4738    -1
```

A/B 的历史 KV 归别卡保存，但本卡仍要算它们的 Q heads。
V3 公开 cache-index 契约当前只承诺合法非负位置；因此本 PR 使用连续临时 slots，
让 V3 正常计算全部行，最后由原有 scatter 处理 owner/padding mask。
把 -1 改成0会破坏历史；整行 early return 会漏算 A/B 的 Q。

## 给算子的需求：场景、能力与可替代项

### R1：DCP 原地 masked store，最高优先级

**场景：** DCP decode、speculative/mixed query、sharded-indexer prefill；
当前 token 在各 DCP rank 都参与 Q 计算，历史 KV 只归一个 owner。

**要求：** `cache_index` 支持 INT32/INT64，并明确 `-1` 的语义：
只跳过该行主 KV 的 latent、RoPE、scale 写入；仍正常计算 Q 和 query_norm。
在地址计算与各组成部分的 store 之前检查有效性，不能先形成负地址或提前退出整行。
其余有效 slot 继续由框架负责映射与合法性，算子无需接收 rank、DCP size 或 block allocator。

**原因：** 并行所有权是框架已算好的信息。V3只需遵守写入索引，不应重复实现分布式拓扑。
Q有效性与KV写入所有权是两个不同条件。

**可替代：** 对不交换当前 token KV 的 DCP 分支，可直接把真实历史 cache 和原始 slots
传给 V3，删除本 PR 的 current-KV workspace、连续 INT64 slots 和额外 scatter。
PCP/DSA-CP 的跨卡接收数据不受这项能力自动覆盖，见R2。

### R2：可选连续 current-KV 输出，覆盖 token 交换场景

**场景：** PCP prefill/mixed/sharded decode，以及 DSA-CP。
不同 rank 只计算不同当前 token，需要交换这批新 KV。

**要求：** 在同一次投影/Norm/RoPE/量化中，可选输出完整当前 packed KV
`[T,1,656]`，允许使用调用方提供的稳定输出缓冲。
当一个有效当前 token 的 history slot=-1 时，其 current-KV 仍必须输出。
支持只产出 current-KV 的模式，或同时按R1写本地历史；二者语义应明确。

**原因：** “本卡不是存储 owner”不能让通信 payload 丢掉这行。
当前 KV 是新计算结果，不等同于从本地历史可读出的行。
输出应保持量化字节和顺序，避免解量化/重新量化或额外 pack。

**可替代：** 本 PR 的 paged 临时 cache 包装与连续 `arange` slots 可以替换为直接输出。
输出通信缓冲本身仍存在，不能把它也宣传为消失。
本 PR 的新增 A5 路径已经避免历史读回；旧 PCP 路径的 `copy_pcp_kv_cache` 也可被该输出替代。

**仍需保留：** HCCL gather，以及把收到的远端 KV 写入本 rank 历史的 scatter。
若还要消除接收后的 scatter，需要独立的通信直写 cache 或通信/写入融合能力；
只增强本地 V3 不能消除这一步。

### R3：graph padding 与有效 query 的独立描述

**场景：** 固定 graph bucket 内 batch缩小、DP空工作、speculative accepted count变化、
某rank没有KV owner但仍有有效query。

**要求：** 复用能表达该场景的 `actualSeqLen`；不足时提供设备侧有效query长度/掩码。
不要用 `cache_index>=0` 推断query是否有效。
有效query应计算，padding输出应有定义；全部slots=-1仍允许全部Q有效。
支持固定地址和固定shape多次replay，不要求host读设备计数。

**可替代：** 本 PR 对padding行也写临时workspace的兼容计算可被跳过；
在R1同时具备时仍可直接写历史。
图bucket和框架已有的token padding/metadata准备不会因此自动消失。

### R4：直接写真实 cache view

**场景：** 当前packed FP8 656，以及后续若覆盖 dense MLA/K3 的交错 BF16 latent/RoPE views。

**要求：** 识别真实 storage offset、page stride、token stride，准确写入对应组成部分。
当前公开 V3 已承诺首轴非连续；这不是需要重复申请的新能力。
如果要覆盖内轴非连续的交错 split view，需要再扩展token维等寻址。

**可替代：** R1结合当前packed布局可删除本PR的DCP staging。
内轴stride扩展可进一步替代K3 dense MLA既有的dense writer + scatter；
该dense/BF16路径没有在本PR中改动，不能计成本PR已有收益。

### R5：BF16 输入 + MXFP8 权重时，内部完成输入量化

**场景：** 想连 V3 前的 `DynamicMxQuant(hidden [T,7168])` 一并融合。

**要求：** BF16输入、MXFP8权重组合，内部执行与当前量化算法相同的分组、scale舍入与饱和策略。
保持query_norm输出与现有indexer量化MatMul的scale格式一致。

**可替代：** `_sfa_preprocess_prolog_v3` 中外部 hidden DynamicMxQuant。
这不是使能DCP的正确性前提；当前PR保留该算子。
query_norm输出已经存在，不需要另提一个“返回q_c”的新算子需求。

### R6：可选 Q 通信输出布局

**场景：** DCP按head汇集本地Q。

**要求：** 可选直接输出当前通信需要的 head-major packed Q，例如
`[H_local,T,512+64]`，或写入约定的out buffer；保持12个真实本地heads。

**可替代：** 当前 `_q_gather_prep_head_major_kernel`，或对应Concat/Transpose适配。
不替代HCCL，也不解决SFA消费端96-head支持；后者应单独向SFA提需求。

### R7：K3.1当前场景需要的“保留tail，跳过旋转”能力

**场景：** K3.1/K3 的 NoPE MLA 保留非零64维 shared-K/tail；本次K3.1已经需要。

**要求：** V3提供独立的 `do_rope=false` 或等价开关，与tail维度分开描述。
保留Q的64维tail、KV的64维shared-K、原权重/输出布局和C8打包，只跳过sin/cos读取与旋转计算。
与MXFP8、query_norm、R1 masked store及R2 current-KV输出组合支持。
这不是 `rope_dim=0`：后者会删除真实的投影和打分维度。

**可替代：** 本PR传入恒等sin/cos的兼容方式与V3内部无效旋转。
若保留Native fallback，框架可按模型的NoPE标志跳过两次 `rope_single`；
必要的tail切片/物化是否还能省掉需看下游stride，不能把关联Slice也算成必然消失。
无需为了关闭旋转删除SFA的64维输入或改动其打分算法。
本PR尚未实现该算子开关，也没有改动Native fallback。

### 仅在扩大全模型范围时追加的能力

- 对本来没有shared-K的模型，`qk_rope_head_dim=0` 是独立的V3能力需求。
- 对只更新上下文KV的分支，可选KV-only模式，避免计算随后丢弃的Q。
- N=12、N=96及query_norm/MXFP8/C8能力按部署版本验收；当前master已声明支持的能力不要重复列成新功能。

## 临时实现与删除条件对照

| 代码 / 当前开销来源 | 完成哪项能力后可删 | 删除边界 |
| --- | --- | --- |
| `_prepare_prolog_v3_workspace` 注册的packed当前cache与连续INT64 slots | DCP：R1+布局契约；PCP/DSA-CP：R2 | 后者仍需要连续通信输出缓冲 |
| `_sfa_preprocess_prolog_v3` 重定向写入temporary cache | R1或R2，按场景选择直接历史写或current-KV输出 | 不能让non-owner行漏Q/通信KV |
| 基类 `_store_prolog_v3_kv` 的DCP写回scatter | R1 | token-exchange后写远端KV的scatter仍保留 |
| PCP/DSA-CP `_store_prolog_v3_kv` 的gather | 不由本地V3消除 | 需通信算法/拓扑层另行优化 |
| 外部 hidden DynamicMxQuant | R5 | 量化数值策略需匹配 |
| Q gather准备kernel | R6 | HCCL与SFA侧layout/head约束独立 |
| 恒等sin/cos与V3内部无效旋转 | R7 | 保留64维tail及其attention打分；不能改成dim=0 |

## 验证与尚待验收

本地CPU组合测试覆盖：路由与加载前fused权重标记、共享buffer所有权/地址、
8个owner分布、所有slots=-1但Q有效、跨128-token页、改变slots后的重复调用、
完整current-KV通信、padding截取、非sharded DCP历史gather顺序、
DSA-CP token准备、connector wait/notify与indexer前Q gather；
NoPE的恒等sin/cos在position变化后仍传入V3，且64维tail保持。
测试的CANN和通信由stub模拟，不能代替设备数值、graph replay或分布式系统测试。

```bash
python -m pytest -p no:cacheprovider --confcutdir=tests/ut/attention \
  tests/ut/attention/test_sfa_prolog_v3_parallel_cpu.py -q
```

合并前的NPU验收至少需要：

1. 真实 `hidden=7168,q_lora=1536,kv_lora=512,tail=64,N=12/96,cos=1,sin=0` 的mode3 V3，
   对比native Q、q_c/scale和有效KV数值；明确容差，不默认bitwise相等。
2. 混合正slot/-1、全-1、有数据→无owner→恢复、跨页和guard bytes。
3. FULL graph反复改变slots和有效batch；确认缓冲地址、tail和sleep/wake恢复。
4. 实际P/D配置中的decode、prefill、mixed及启用的CP组合，包含非owner远端当前KV。
5. 同代码/同bucket前后prof：确认出现V3、重复q_c量化消失、Q通信仍与indexer重叠；
   同时统计临时scatter/通信，不用旧kernel时间求和替代实测TPOT收益。

参考：[CANN V3 当前公开契约](https://raw.gitcode.com/cann/ops-transformer/raw/master/attention/mla_prolog_v3/docs/aclnnMlaPrologV3WeightNz.md)。
文档获取日期为2026-10-26；master契约不等于已部署CANN二进制的验收结果。
