# AttnResFwd

## 功能说明

`AttnResFwd` 是 Kimi K3 的注意力残差融合算子。单个 Torch 入口
`torch.ops._C_ascend.attn_res_fwd` 将可选的 BF16 加法、残差 bank 混合、
可选的输出 RMSNorm，以及 bank 写回放在一次调用中。源码注册覆盖
A2、A3 和 A5，小 batch 协作路径同时接入三类平台。已在 Ascend910B3 和
Ascend950PR_9579 上完成本仓库源码的原生构建、安装及完整算子精度验证，
包含大 H 分段用例。A5 使用独立 RegBase 协作实现；A3 仍需对应硬件验证。

令 `p` 为 `prefix_sum`（有 `addend` 时先做 BF16 加法），`v_i` 为
`block_residual` 中前 `num_valid_blocks` 行，并令最后一行 `v_N=p`。
启用 `mix` 时，每行先按 `norm_eps` 做 RMSNorm，再与 `norm_weight`、
`proj_weight` 相乘并沿隐藏维求和，所得分数经 softmax 后对原始 `v_i`
加权求和并舍入到 BF16。`mix=False` 时直接使用 `p`。传入
`output_norm_weight` 时，对混合结果再做一次 RMSNorm。

## 接口与参数

```python
output, raw_prefix, materialized = torch.ops._C_ascend.attn_res_fwd(
    prefix_sum, addend, block_residual, proj_weight, norm_weight,
    norm_eps, num_valid_blocks, output_norm_weight=None,
    output_norm_eps=1e-5, block_write_idx=-1,
    return_materialized=False, mix=True, optimize_prefill=False,
)
```

| 参数 | 形状与约束 | 作用 |
| --- | --- | --- |
| `prefix_sum` | `[T,H]`，BF16，连续 | 当前层的残差前缀。 |
| `addend` | `None` 或 `[T,H]`，BF16，连续 | 可选的前层输出；加法结果以 BF16 供后续计算。 |
| `block_residual` | `[T,S,H]`，BF16；每行连续，token 间可有 stride | 残差 bank；仅前 `num_valid_blocks` 行参与混合。 |
| `proj_weight`、`norm_weight` | 分别为 `[1,H]`、`[H]`，BF16，连续 | 混合分数的投影和 RMSNorm 权重。 |
| `norm_eps`、`num_valid_blocks` | `norm_eps` 为 FP32 可表示的有限正数；`0 ≤ num_valid_blocks ≤ S` | 混合归一化参数和有效 bank 行数。 |
| `output_norm_weight`、`output_norm_eps` | `None` 或 `[H]`，BF16，连续；传入权重时 epsilon 为 FP32 可表示的有限正数 | 可选的输出 RMSNorm。 |
| `block_write_idx` | `-1` 或 `[num_valid_blocks,S)` 中的行号 | 将 `raw_prefix` 写入尚未参与本次混合的 bank 行；`-1` 表示不写回。 |
| `return_materialized` | `bool` | 为真时单独保留归一化前的混合结果。 |
| `mix` | `bool` | 为假时跳过 bank 混合，用于前层或只做加法的路径。 |
| `optimize_prefill` | `bool` | 请求 prefill 策略；满足输出归一化、每核多 token 和 UB 容量条件时复用缓存权重。 |

所有 Tensor 必须位于同一设备。`output`、`raw_prefix` 和
`materialized` 均为 `[T,H]`、BF16。无 `addend` 时 `raw_prefix`
复用输入 `prefix_sum`；`return_materialized=False` 时
`materialized` 复用 `output`。写回只修改指定的 bank 行，不修改
`prefix_sum` 或 `addend`。`T=0` 可走空输出路径。
启用 bank 写回时，`block_residual` 不得与其他只读输入共享存储；Torch 入口会在
提交 kernel 前拒绝这类别名。关闭写回时仍允许只读输入共享 bank 存储。
底层 ACLNN 调用方同样需要保证写回 bank 与其他输入不重叠。

## 分核与数据复用

令 token 数为 T、有效历史行数为 N、候选行数为 R=N+1、可用 AIV 核数为 C。
每次调用只启动一个 kernel。完整 H 能否驻留由 UB 容量决定，不以7168作为硬编码边界。

### 全局行并行（40030）

1. 将 T*R 个完整 H 打分任务按核号步进分发，启动 `min(C,T*R)` 个核。
   每行计算 RMSNorm 与投影点积，在独占的32字节 workspace 槽写一个 score。
2. 所有启动核执行一次 `SyncAll<true>()`，等待分数与融合 prefix 就绪。
3. 启动核数为 U 时，token t 的输出核为 `floor(t*U/T)`，每个 token 有唯一输出核。
   该核对 R 个 score 做 softmax，读取原始候选行并对完整 H 加权累加。
4. 混合结果先舍入 BF16，再由该核完成可选的输出 RMSNorm，无第二次核间同步。

打分先处理 prefix，score 存储仍为历史行在前、prefix 在后。无任务循环覆盖时，
输出 owner 可复用驻留的 BF16 prefix；其余情况重新读取，避免使用已覆盖的中间量。

### Token 核组（40040）

Host 比较全局调度和均匀 token 核组的关键打分波数，选择不增加波数的最小组大小。
多核组还需减少 worker 数并摊销重复权重读取；不满足时选择全局行调度或老 kernel 的单核 token 模式。
核号 `core/groupSize` 确定 token，`core%groupSize` 确定组内位置。
leader 保留原始 BF16 prefix，并按 UB 余量缓存本核负责的历史候选行。

- 多 worker 组各自打分，写独占 score 槽后，全体 AIV 执行一次就绪同步。
  leader 完成 softmax、完整 H 加权和输出 RMSNorm。
- 规划结果为单 worker 组时，Host 拒绝该协作计划，转入原有的 `RESIDENT/RELOAD` 选择逻辑。
  这种执行方式统一称为“单核 token 模式”，由老 kernel 按 token 分核。
- 完整行可容纳、协作收益不足的场景，同样交给老 kernel。
  高 token 占用时，统一比较关键路径打分工作和重复权重读取，收益余量不足时回退。
  不再使用 A2/A5 固定省2行、6行的门槛，没有具体 B/N 白名单。

A5 的 UB 预算计入实际分配：直接从 `rowBf16_` 搬出，不分配未使用的输出队列；
单 worker 组也不分配 GM 分数队列。余量用于缓存更多 BF16 候选行。
核组 leader 按 UB 余量缓存候选行，输出仍由一个 owner 完成完整 H。
源码保留上一版单核 token 核组的对照实现，但当前 Host 不再发射 `groupSize=1` 的40040，
因此其四路完整驻留寄存器累加不属于当前默认执行路径。老 kernel 的进一步优化单独进行。

完整行结果在 `V_MTE3` 事件后直接 `DataCopyPad` 写 GM，等待 `MTE3_V` 再复用。
A2/A3 另有 UB 地址 padding、循环外 Counter mask、BF16 多 repeat Copy 和归约尾块初始化；
这些调优不直接套用到 A5。A5 使用独立 RegBase 算术与归约实现。

### 大 H 与其他路径

协作框架要求 T 不超过 C/2、H 至少512、R 在2到128之间，并由 Host 核对 UB 预算。
完整行放不下时保留 H 分段：先归并平方和求整行 invRms，再归并分段 score，
输出按 H 分段；启用输出 RMSNorm 时还要归并输出平方和。这需要额外同步，
不承诺一次 SyncAll。超过所有支持的分段预算时明确报错。
不满足协作框架条件的其他 shape、非混合及 prefill 路径保留对应实现。
当前 B=1/4/8/16、N=1到8、H=7168 的目标选路如下：

| 平台 | 使用老 kernel 的单核 token 场景 | 其他场景 |
| --- | --- | --- |
| A2 | B=16，N=1到5 | N 行并行或多 worker token 核组 |
| A5 | B=16，N=1到6 | N 行并行或多 worker token 核组 |

Host 通过 `ShouldUseCooperativeKernel` 控制准入，仅接受非空且 `tokenGroupSize!=1` 的计划。
生产代码没有 B/N 白名单；上表是该通用规则在目标矩阵中的结果。
老 kernel 根据 UB 容量选择 RESIDENT 或 RELOAD，不强制指定某个旧 tiling key。

保守准入以行工作单位估计收益。令 P 为候选打分核数、W 为最慢核的打分轮数、R=N+1。
在 `T>C/4` 时，仅当 `T*(R-W) > 2*(P-T)` 才采用协作方案：
左侧描述相对一核一个 token 缩短的关键路径工作，不表示实际少算了候选行；
右侧对应额外核读取 projection 和 norm gamma 两个 BF16 权重行的开销代理。
等号不留同步余量，也回退。两类行具有相同 H 和 BF16 宽度，采用相同的行单位比较；
这是保守启发式，不是硬件时延预测，也不保证所有 shape 最优。低 token 占用保留 N 并行。
完整行不满足 UB 预算时仍走 H 分段，本准入仅控制完整行方案。

## 校验与测试

Torch、ACLNN 和 Tiling 检查 BF16 dtype、形状、stride、epsilon、整数溢出和 bank 写槽。
投影严格为 `[1,H]`，epsilon 须为 FP32 可表示的有限正数；写槽不得覆盖有效历史行。
空 token 同样先校验元数据与 dtype。Torch 拒绝写回 bank 与只读输入共享存储。
原生 ACLNN 调用方也须保证可写 bank 不与其他输入重叠。

- NPU：`tests/e2e/nightly/single_node/ops/singlecard_ops/test_attn_res_fwd.py`
  和同目录 `test_attn_res_fwd_cooperative.py`。
- CPU：`tests/ut/ops/test_attn_res_fwd_parallel_plan.py`。真实 Host planner 与 kernel
  控制流检查包括任务覆盖、唯一输出 owner、UB/workspace、实际 score 槽写入和 bank 读取，
  以及单核 token 模式零次、多核完整行模式一次同步。CPU 替身不证明异步流水或硬件加法树。
- 上述 `41e163a30` 版本在 A2/A5 各通过153条 NPU 用例；含四条大 H、完整驻留尾块边界、
  可选加法/归一化/materialized、带 stride 的 bank、写回和非法 FP16/FP32/INT32 拒绝。
  五个 CPU 方法通过，每种架构49条协作和5条旧路径回归。

## 41e163a30 历史性能记录（本次选路调整前）

以下数据来自 `41e163a30`，不代表当前回退老 kernel 后的性能。

2026-10-30，在 Ascend910B3（40 AIV，卡6）及 Ascend950（56 AIV，卡3）验证最终源码。
最原始基线为 `ef983c314`，本轮前为 `bdcf63874`；三个版本均加 `-g`，
原始 A2 仅补一行平台注册，不改计算 kernel 与 tiling。
范围为 BF16、融合 add/输出 RMSNorm、B=1/4/8/16、N=1到8、H=7168。
四轮版本和 N 顺序交替，每组预热30次、采样100次，每 shape/版本400个采样。
每平台48份原始 `kernel_details.csv`、38,400个采样输出逐次 CPU 对照和 prefix 精确比较，
以及采集前/中/后设备进程占用记录均保留。实际 kernel 路径另外用 Host tiling 日志和
msprof BasicInfo 证明；BasicInfo 单次时长不混入性能均值。

| 平台 | B,N,H | 最原始 μs | 本轮前 bdcf μs | 最终 μs | 相对 bdcf 耗时降低 |
| --- | --- | --- | --- | --- | --- |
| A2 | 16,3,7168 | 14.2598 | 14.1454 | 10.8017 | 23.64% |
| A2 | 1,8,7168 | 18.3325 | 8.9619 | 8.9163 | 0.51% |
| A2 | 4,8,7168 | 18.9024 | 13.1860 | 13.0121 | 1.32% |
| A2 | 8,8,7168 | 19.5897 | 15.2298 | 15.0765 | 1.01% |
| A2 | 16,8,7168 | 21.4906 | 17.9058 | 17.8466 | 0.33% |
| A5 | 16,1,7168 | 6.6922 | 6.2882 | 6.1736 | 1.82% |
| A5 | 16,2,7168 | 7.7637 | 7.3115 | 7.1628 | 2.03% |
| A5 | 16,4,7168 | 9.2523 | 9.3611 | 9.1622 | 2.12% |
| A5 | 16,6,7168 | 11.3978 | 11.4417 | 11.1303 | 2.72% |
| A5 | 1,8,7168 | 12.7652 | 7.5290 | 7.5200 | 0.12% |
| A5 | 4,8,7168 | 13.1171 | 8.4787 | 8.4896 | -0.13% |
| A5 | 8,8,7168 | 13.2714 | 9.4012 | 9.4248 | -0.25% |
| A5 | 16,8,7168 | 13.5607 | 10.8586 | 10.7741 | 0.78% |

32组几何平均加速比为 A2 `1.011156x`、A5 `1.004305x`；相对 bdcf 分别18/32、21/32组
均值改善，最差分别慢1.67%和0.33%。本轮64个平台/shape组合的均值均低于同轮最原始基线。
A5 完整驻留的四组（B=16、N=1/2/4/6）四轮均改善，模式内几何平均加速2.224%。
A5 的整体增益低于初筛0.5%自动保留阈值；保留是为完成全场景优化框架覆盖，且受影响模式
持续受益，不声称全局显著加速。完整证据包含全部负收益和被弃用后重跑的占用窗口。

这些是 kernel 时延，不代表整网吞吐。全仓 CI、A3 真机和大 H 性能尚未覆盖。
完整矩阵保留全部负收益与逐轮波动，不以较好的单轮替代独立均值。

## 首次单核 token 选路调整的历史验证（23c0b1631）

以下为23c0b1631首次回退规则的数据，不代表后续放宽准入后的全部场景。
当时 A2/A5 各153条NPU精度/参数用例通过，CPU五个测试方法通过。
以下为本次两轮对照，均带`-g`，H=7168、BF16、融合add/输出RMSNorm；
每shape/版本200个采样。正数为回退后耗时降低，负数表示暂时变慢。

| 平台 | B,N | 41e单核token μs | 老kernel μs | 耗时降低 |
| --- | --- | --- | --- | --- |
| A2 | 16,1 | 8.1260 | 10.6822 | -31.46% |
| A2 | 16,2 | 9.4273 | 12.2654 | -30.11% |
| A2 | 16,3 | 10.8906 | 13.7183 | -25.96% |
| A5 | 16,1 | 6.1661 | 6.7894 | -10.11% |
| A5 | 16,2 | 7.1636 | 7.8716 | -9.88% |
| A5 | 16,4 | 9.1735 | 9.3727 | -2.17% |
| A5 | 16,6 | 11.1321 | 11.5039 | -3.34% |

旧kernel算术尚未针对这些场景优化。本次按方案边界保留回退，性能数据作为后续老kernel优化基线，
不宣称回退本身有性能收益。每平台16份原始CSV、12,800个采样输出逐次CPU对照、
prefix精确比较和输入保护均通过；输入/参考、源码与安装包哈希和私有vendor映射已核对。

## 资源驱动的保守准入验证

本轮移除固定省2行/6行的门槛，按关键路径工作与额外权重读取比较，
扩大旧kernel范围。本次157条NPU用例/平台通过；新增B12、B20及H1537、4096、8193，
CPU每种架构53个候选kernel与5个旧路径场景通过，并扩展Host组合与边界断言。
A2设备6、A5设备1各做两轮配对对照：每shape/版本200采样、每平台16份CSV和12,800次输出检查。
本次H7168矩阵推导出A2 B16/N1到5、A5 B16/N1到6走旧kernel，其他保留跨核打分；
新增回退的实际key另经BasicInfo核对。其余B、H、核数和UB容量按相同规则计算。

| 新增回退场景 | 23c μs | 放宽后 μs | 耗时降低 |
| --- | --- | --- | --- |
| A2 B16/N4/H7168 | 14.6749 | 15.6604 | -6.72% |
| A2 B16/N5/H7168 | 15.6810 | 17.1493 | -9.36% |
| A5 B16/N3/H7168 | 7.9456 | 8.9305 | -12.40% |
| A5 B16/N5/H7168 | 9.1089 | 10.5868 | -16.23% |

负数表示变慢；本次是按方案边界放宽旧kernel范围，旧kernel算术尚未优化。
以上数据作为后续旧kernel优化基线，不声称保守代理能预测所有shape的性能。
