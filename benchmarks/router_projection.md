# A3 小 M Router 投影原型

## 状态

这是可审查的实验实现，默认关闭。基于私仓 `releases/v0.30.0` 的
`9d6b0d4c2b57ad421f301ace6260e137b3915a7a`，不包含独立 DCP 实验分支的提交。
尚未在 NPU 编译、验证或测量，不能宣称已有性能增益。

目标是 Kimi MoE 的 `self.gate(hidden_states)`：

```text
X[M,K] × W[N,K]ᵀ → logits[M,N] → 原有路由 Top-K → Dispatch
```

原实现是 `torch.mm(x, weight.t(), out_dtype=torch.float32)`。
本次 A3 profile 的 M=3、K=7168、N=896；M 会随请求数、DSpark 和 SP 改变。
原型覆盖 M=0..16，N/K 可以有尾部，不把模型尺寸写死。

## 改了什么

| 文件 | 内容 |
|---|---|
| `vllm_ascend/ops/triton/router_projection.py` | 新增 `_small_m_router_projection` kernel 与分配/调用包装 |
| `vllm_ascend/ops/fused_moe/gate_linear.py` | 接入候选；保留原矩阵乘回退与 `(logits, None)` 返回接口 |
| `vllm_ascend/device/hardware_profile.py` | 仅给 A3 注册原型能力，A5 不选择该实现 |
| `vllm_ascend/envs.py` | 集中定义一个实验开关，默认 0 |
| `tests/ut/ops/test_router_projection_cpu.py` | 对实际 kernel Python 函数体做 NumPy 原语模拟，检查索引/尾部/数值 |
| `tests/ut/ops/test_gate_linear.py` | 补充集成、能力选择和强制 FP32 回退测试 |
| `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_router_projection.py` | NPU 数值、真实路由、近似相等分数、非连续行和图回放测试 |
| `benchmarks/router_projection.py` | 同设备、同输入 eager/graph A/B，保存每轮原始时间 |

没有修改模型层的参数列表、专家选择公式、QLI 或 DCP 接口。
新增的性能 kernel 只有 `_small_m_router_projection`；没有额外 normalize、pack 或归约 kernel。

## 原型如何计算

一个 program 计算最多 4 个 token 对 8 个专家的分数，沿 K 按 256 个元素分块。
每块专家权重在这 4 行之间复用，乘法和累加采用 FP32，最终直接写 logits。
二维逻辑 grid 是 `(ceil(N/8), ceil(M/4))`；M=3,N=896 时有 112 个独立 program。
没有原子操作、split-K workspace 或第二次 kernel 启动。

主要 FP32 乘积 tile 为 32 KiB，另有权重 8 KiB、输入 4 KiB、累加器和编译器临时值。
这些仅是设计估算；实际 UB、溢出和调度必须由目标编译结果确认。
没有在源码中假定设备核数或 UB 容量。

输入 X/权重为 BF16，输出为 FP32。所有 M/N/K 尾部都有显式 mask。
允许 ND 张量有正的行间隔，但要求内层连续且行不重叠。
NZ 等内部物理布局不能直接用 ND stride 读取，因此会回退。

## 启用与回退

服务启动前设置，切换需要重新创建模型和捕获图：

```bash
# baseline
export VLLM_ASCEND_ENABLE_SMALL_M_ROUTER=0
# candidate
export VLLM_ASCEND_ENABLE_SMALL_M_ROUTER=1
```

只有同时满足 A3 能力、BF16 gate、FP32 logits、无 bias 的 gate 才会启用。
M>16、不支持的维度/stride/物理格式、有梯度需求等情形继续走原逻辑。
强制 FP32 和 A5 路径保持原实现。16 是实验覆盖边界，不是测出的性能交叉点。

符合条件的 opt-in gate 在加载时跳过权重 NZ 转换，使 Triton 能读取 ND 权重。
没有运行时 weight.contiguous()、权重副本缓存或每次 forward 的格式转换。
**因此该 gate 的大 M 回退也会使用 ND 权重**：验收必须包含 prefill/大 M，
不能只测 M=3 就宣布整个服务无退化。

## 精度要求

FP32 输出不代表与 Cube 的归约顺序相同。输入 BF16 的乘积虽可用 FP32 表达，
求和顺序仍可能改变末位，接近 Top-K 边界时可能改变专家选择。

- logits 容差在实机测试前固定为 `atol=2e-4, rtol=2e-5`，失败时不得自动放宽。
- dtype、shape、NaN/Inf 分类必须一致。
- 测试原有 `moe_gating_top_k`：专家 ID 要完全一致，权重满足上述容差。
- 包含随机输入、完全/接近相等的专家分数、抵消输入、尾块、非连续行、图重放更新。
- 人工数据通过后仍需使用真实 checkpoint 权重和 hidden states 检验实际路由。

## 验证命令

CPU 索引模拟独立运行，不需要安装 torch/NPU：

```bash
python tests/ut/ops/test_router_projection_cpu.py
```

已通过该模拟；它不是 Triton 编译和 NPU 正确性的证据。

在安装了此分支的 A3 环境运行：

```bash
pytest -q tests/ut/ops/test_gate_linear.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_router_projection.py
```

全部正确性通过后再测算子 A/B：

```bash
python benchmarks/router_projection.py \
  --tokens 1 2 3 4 7 8 15 16 32 \
  --baseline-format nd --output results/router-nd.json
python benchmarks/router_projection.py \
  --tokens 1 2 3 4 7 8 15 16 32 \
  --baseline-format nz --output results/router-nz.json
```

第一组排除权重格式变化，第二组比较原先 NZ 权重路径（仅在运行时支持时执行）。
M>16 的 candidate 标记为 ND `torch.mm` 回退。可增大 `--tokens` 覆盖 prefill。
脚本先编译、验证 logits 和路由，再交替测 A/B，输出 eager/graph 的原始样本及中位数。
首轮编译不计入耗时，失败会终止；部分 JSON 只代表已完成的行。
微基准不包含 shared expert 并发；还需服务图内验证及配置/有效 KV 对齐。

## 编译与交付限制

没有修改 C++/AscendC 源码，通常不需要重新编译全部自定义算子。
需要 Python 导入确实指向此分支，首次执行由 Triton JIT 编译，正式采样前应完成热身。

本次本地检查包括 CPU 模拟、语法与针对变更文件的 Ruff 检查。
Windows 环境没有 torch/vLLM/NPU，集成 UT 和设备测试未执行。
尝试执行仓库 `format.sh ci`，被缺少 `pre-commit` 工具阻塞；单独检查不等同全量 CI。
后续需补齐 CI、NPU 编译和路由精度证据后再考虑默认启用。
