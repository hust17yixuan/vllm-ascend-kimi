# Kimi K3.1 Ascend 适配交接

更新时间：2026 年 10 月 25 日，UTC+8。面向使用另一台电脑、另一套 agent 的接手人。所有关键代码在私仓 PR，启动脚本、测试请求和响应在服务器持久目录，不需要原电脑的状态或私钥。

## 1 接手目标和执行顺序

用户确定的下一轮优先级如下，按此顺序推进：

1. 新 W4A8 权重到位后，**优先修复 prefix cache 的实际命中及命中后的正确性**。开关必须保持开启；仅启动参数存在不代表功能通过。
2. **全量验证 GPQA 精度**，同时补齐长输入、长输出、跨 block、多并发和四个 DP 的正确性覆盖。逻辑、事实、最终答案正确即可，不因回答风格或第一次没有遵守格式标签单独判错。
3. 参照 **vLLM Ascend 0.30.0 Kimi K3 文档**逐项叠加适用于 K3 的特性，完成组合回归。
4. 在 **A3 集群**实现并验证 query head padding 方案，跑通真实权重整网，再完成该平台支持的全部特性及组合验证。

明天的新量化权重预计释放更多显存。今晚的显存不足保留记录，**不作为明天第一优先级**；新权重下先重新评估实际显存。

下一轮新权重验证的 `gpu-memory-utilization`、`max-model-len`、`max-num-batched-tokens` **优先采用 0.30.0 文档中对应硬件及 P/D 角色的值**。今晚 `32K / 0.94 / P batch 8K` 只是快速验证精度的临时方案。

持续约束：

- 生产适配仅修改 `vllm_ascend/`，沿用 Kimi K3 modeling，复用现有 DSA 后端；不要修改上游 vLLM 或原始模型文件来绕过问题。
- 保留 `VLLM_USE_V2_MODEL_RUNNER=1`；950 当前基线保留 DCP8、EP、FP8 主 KV 和 FP8 indexer cache、prefix cache。
- 减专家等验证改动不进入适配 PR。当前真实权重运行保留 93 层、896 个 routed experts。
- 每次报错同步原始信息、原因证据或待验证假设、代码 diff 和复测结果。不要用更换 proxy 掩盖模型或缓存问题。
- 新机器首次成功接入后优先添加**接手人自己的专用 SSH 公钥**，保留已有条目并避免重复追加，再用仅公钥、BatchMode 验证。原电脑私钥留在原电脑，不转发。

## 2 私仓代码和容器

| 项目 | 位置或状态 |
| --- | --- |
| 私仓 | `https://github.com/hust17yixuan/vllm-ascend-kimi` |
| 当前 PR | [PR 4](https://github.com/hust17yixuan/vllm-ascend-kimi/pull/4) |
| PR 分支 | `codex/kimi-k31-dsa` |
| 基线分支 | `releases/v0.30.0` |
| 本次运行修复提交 | `d9194a1fd92e4a8ab36b0a4248cf15e116a319be` |
| 原 PR 提交 | `2740e82cd6c0c4200c7a83f2dd57067a8193e316` |
| 0.30.0 参考基线 | `9126e3af2d4c596c407492169cf1ae15b45a78ff` |
| 八台容器名 | `k31_test_1025` |
| 容器内 Ascend 源码 | `/vllm-workspace/vllm-ascend`，editable 安装 |
| 容器内上游 vLLM | `/vllm-workspace/vllm`，未修改；HEAD `ced6857afa0ea7b2e3f0846a62e1394e90f15607` |
| 宿主机及容器共用脚本目录 | `/home/wyx/k31_pd_1025` |
| 今晚权重目录 | `/mnt/share/weight/Kimi-K3.1`，只读挂载 |
| 交接文件和代码快照 | `/home/wyx/k31_pd_1025/handoff` |

镜像如下；这是 **Ascend950 镜像，A3 应选匹配 A3 的镜像和算子环境**：

```text
harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend:nightly-ci-releases-v0.30.0-a5-cann9.2.0_20261022115200-20261024-r35
```

镜像元数据仍显示 `vllm 0.30.0+empty`、`vllm-ascend 0.30.0rc2.dev237+gef47170f3`。实际适配版本以 **源码 git commit 和文件校验**为准，不能只看包版本字符串。

新电脑从私仓接手代码：

```bash
git clone https://github.com/hust17yixuan/vllm-ascend-kimi.git
cd vllm-ascend-kimi
git fetch origin codex/kimi-k31-dsa
git switch --track origin/codex/kimi-k31-dsa
git log -5 --oneline
git status --short
```

不要在未检查容器已有修改前执行 `git reset --hard`。服务器保存了源代码 bundle、文件哈希和运行脚本，网络暂时不能访问 GitHub 时也可核对及恢复。

## 3 现有八机拓扑和接入

当前八台是直连 root SSH、端口 22；此前跳板机后的 21 至 28 节点属于历史环境，不是本轮集群。接手人需要已有私仓和集群访问权限；文档不包含密码、Token 或私钥。

| SSH 地址 | data0.3001 地址 | 角色 |
| --- | --- | --- |
| 141.61.52.179 | 172.27.15.179 | P rank 0，P master，proxy |
| 141.61.52.183 | 172.27.15.183 | P rank 1，headless |
| 141.61.52.187 | 172.27.15.187 | P rank 2，headless |
| 141.61.52.191 | 172.27.15.191 | P rank 3，headless |
| 141.61.52.220 | 172.27.15.220 | D DP rank 0，D master |
| 141.61.52.224 | 172.27.15.224 | D DP rank 1 |
| 141.61.52.228 | 172.27.15.228 | D DP rank 2 |
| 141.61.52.232 | 172.27.15.232 | D DP rank 3 |

每台 8 张 Ascend950DT。P 为四机 TP8 / PP4，层划分 `24,24,24,21`；D 为四机 DP4 / TP8 / DCP8，跨四个 DP 形成 global EP32。所有通信网卡使用 `data0.3001` 及其对应 IP。

P master 端口 `41000`，D DP RPC `13345`；P 主实例和各 D API 端口 `8000`；KV 端口 P `30100`、D `30300`。统一入口 `http://172.27.15.179:8080`，served model name 为 `kimi`。

### 当前进程状态

交接收尾时 P 集群已因长请求中的 MegaMoE OOM 退出，P0 `:8000/health` 连接拒绝；四个 D 的 `:8000/health` 返回 200，proxy `:8080/healthcheck` 返回 200。**后两者不代表整套 PD 服务可用。**容器及持久文件保留。

开始下一轮前读取现场进程和 NPU 占用，再协调恢复 P/D。切换权重或改变 KV 配置时应协调重启所有相关 P/D 实例，避免旧模型、旧缓存布局混用。不要重复拉起同一个节点上的模型或清理其他人的进程。

## 4 启动脚本和下一轮参数

全部持久脚本在 `/home/wyx/k31_pd_1025`：

| 文件 | 用途 |
| --- | --- |
| `cluster.env` | 权重、IP、端口等集群公共配置 |
| `node.env` | 当前节点角色、rank、预期 IP，逐节点不同 |
| `common.sh` | 通信环境、MRV2、主 KV 和 indexer dtype、公共启动参数 |
| `run_prefill.sh` | P TP8 / PP4；非主 rank 自动 headless |
| `run_decode.sh` | D TP8 / DCP8，FULL_DECODE_ONLY |
| `launch_decode_dp.sh`、`launch_online_dp.py`、`run_dp_template.sh` | 外部 DP 启动入口和模板 |
| `run_proxy.sh` | 标准非 layerwise Mooncake pull proxy |
| `load_balance_proxy_server_example.py` | 未修改的官方 0.30.0 proxy |
| `make_w4a8_override.py` | 今晚临时激活动态 MXFP8 的 HF override，接新权重时重新核对 |
| `start_local.sh`、`supervise.py` | 模型及 proxy 的受管启动和进程记录 |
| `check_status.py` | 服务状态检查 |
| `eval/pd_scenario_check.py` | 定向四 DP、GSM8K、长请求、prefix、并发测试 |
| `eval/gsm8k_eval.py` | 旧 GSM8K 评测辅助脚本；**不等于 GPQA 评测器** |

### 今晚临时参数

P/D 均 `max-model-len=32768`、`gpu-memory-utilization=0.94`；P `max-num-batched-tokens=8192`，D 为 `768`。P max seqs 32，D max seqs 8。P eager；D `FULL_DECODE_ONLY`。Prefix caching 开启；两类 cache 都是 FP8，block 和 CP interleave 都是 768。

P 启用 shared expert DP、`enable_fused_mc2=2`，shared expert overlap 关闭、MLAPO 关闭。D 配置 shared expert overlap、MLAPO、recompute scheduler。配置存在及短请求成功，**不代表所有分支、所有组合均已验证**。

PCP 当前关闭；此前 PCP8 / TP1 / PP4 试验在初始化阶段停滞，用户已叫停，没有成功验收。MRV2 不会默认开启旧版 `enable_dsa_cp`；不要把该开关或 PCP 记作已通过。

### 新量化权重优先采用的文档参数

先用 0.30.0 第 5.2 节基本 PD 配置；第 5.3 节的 1M 配置作为后续长上下文叠加项。950 的 DCP8 是用户保留要求，基本 PD 文档的 DCP 默认值不能覆盖这个要求。

| 参数 | 950 P | 950 D | A3 P | A3 D |
| --- | --- | --- | --- | --- |
| `gpu-memory-utilization` | 0.80 | 0.80 | 0.80 | 0.80 |
| 基本 PD `max-model-len` | 262144 | 262144 | 262144 | 262144 |
| `max-num-batched-tokens` | 16384 | 768 | 8192 | 8192 |
| 文档 TP / PP | 8 / 4 | 8 / 1 | 16 / 4 | 16 / 1 |
| 文档 D DP | — | 4 | — | 4 |
| 长上下文 DCP | — | 8 | — | 16 |
| 文档 D block / interleave | — | 768 / 768 | — | 384 / 384 |
| HCCL 模式 | CCU_SCHED | CCU_SCHED | unset，AICPU | AIV |
| HCCL_BUFFSIZE | 800 | 800 | 1024 | 1024 |

文档 A3 的 PP 划分为 `25,25,24,19`；当前 950 为 `24,24,24,21`。A3 应按新权重、16 卡布局和实际 DSA/KDA 层分布核对；不能只改设备名照搬 950 脚本。长上下文 1M 模式 `max-model-len=1048576`，长度包含输入和输出；实际可用显存以新权重加载后测量为准。

## 5 已提交的适配范围

原 PR 已包含 Kimi K3.1 架构注册、嵌套 DSA 配置映射、Kimi K3 modeling 复用、DSA 后端接入、NoPE/RoPE 兼容、MRV2 hybrid cache 和非量化 gathered 96 heads padding。

本次补交原来仅存在于容器和工作区的六个生产文件及六个配套 UT：

| 生产文件 | 改动 |
| --- | --- |
| `quantization/configs/compressed_tensors_config.py` | 识别明确声明动态 MXFP8 activation 的 MXFP4 checkpoint，分派既有 W4A8_MXFP 实现 |
| `worker/v2/attn_utils.py` | hybrid indexer K 和 FP32 scale 使用正确的逐 page backing 和 stride |
| `attention/indexer.py` | strided cache 按 block/token 索引原位写入，避免 flatten 后写到副本 |
| `device/device_op.py` | 950 FP8 SFA 的本地 12 到 16、聚合 96 到 128 heads padding，输出及 LSE 裁回后再走 DCP merge |
| `platform.py` | 保留 Kimi hybrid PD 的 kernel interleave，允许 manager block 为其倍数 |
| `distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py` | 按 producer PP 层所属 group 取 block table，并将 DCP token stripe 映射到物理 kernel block；indexer/KDA 保留独立传输路径 |

上表路径相对于 `vllm_ascend/`。本次相关回归测试 **1146 passed, 1 skipped**。Ruff 0.14.0 lint、format 和 Markdown lint 通过；`git diff --check` 通过。全量 `format.sh ci` 因当前执行环境缺少 `pre-commit` 未完成，不能记为全套 CI 已通过。上游 vLLM 保持未修改。

**不应恢复的改动**：此前为显存 profiling 临时增加的 KDA 预热修改已经按用户要求回退，`ops/kimi_kda.py` 及其 UT 不含该试验差异。错误 INT8 cache 尝试、减专家配置和临时权重改写均不进入本次生产提交。

当前 950 FP8 padding 不等于 A3 已适配：A3 的 dtype、native tiler group 集合、LSE 和 layout 还需单独验证。

## 6 今晚验证结果

下列主要结果来自当前 `32K / 0.94 / P batch 8K` 临时配置；不要与更早的减专家 dummy 或旧跳板机试验混用。

| 场景 | 结果 | 边界 |
| --- | --- | --- |
| 定向四 DP 短请求 | 12 / 12 通过，每 DP 3 条 | 有实际答案校验 |
| GSM8K 五样本提示贪心冒烟 | 16 / 16 正确，每 DP 4 条 | 仅前 16 题，不是全量，更不是 GPQA |
| 定向四 DP，32 客户端并发 | 32 / 32 通过，每 DP 8 条 | 数值逻辑校验通过，中文输出可读 |
| 实际运行并发峰值 | 每个 D 1 running、7 waiting | 是 32 客户端负载和排队，不能写成 32 路 decode 同时驻留 |
| 约 1K、2K 背景检索与计算 | P-only 和 PD 均正确 | 部分旧脚本因格式标签判 false，人工按逻辑可判通过 |
| 约 6K、9K 背景检索 | 漏答；9K PD 有错误的“资料未提供”断言 | P-only 也存在遗漏，尚不能归因于 PD 传输 |
| 8213 tokens 长输入 | HTTP 200，无 OOM | 未按问题给出检索和算术答案，不能算精度通过 |
| 约 28.7K 重复前缀，5 请求 | 请求返回；实际 P cache hits 增量均为 0 | 5 条逻辑答案均未通过，prefix 功能未验收 |
| 24K 输入及长输出，4 DP | 未通过 | D0 返回 1482 tokens，含内部协议标记；其余 P prefill 后续 500 |
| 标准 proxy，32 客户端并发 | 0 / 32 成功 | 与长请求压力重叠，P 故障后 500，不能直接认定 proxy 自身有缺陷 |
| 全量 GPQA | 未执行 | 下一轮高优先级任务 |
| A3 padding 整网 | 未执行 | 当前八机全部为 950 |

24K 长输出的 D0 文本包含 `<|open|>tools<|sep|>` 等内部协议标记。旧脚本还因实际输出 1482 小于要求的 1536 tokens 判失败；这个长度判据应与逻辑精度分开。协议标记泄漏、重复展开需要检查，不能仅因为 UTF-8 可解码就认定“没有乱码”。

单算子辅助诊断：KDA 整段 256 tokens 与两段 128 tokens 连续 state 的输出和最终 state 差异均为 0。只说明该小 shape 的 state 传递方向一致，**不证明整网 chunk metadata、prefix 恢复或长上下文精度正确**。

## 7 第一优先级 prefix cache

### 现象和定位依据

P 参数明确开启 prefix caching，但同一长前缀重复请求后 `vllm:prefix_cache_hits_total` 的增量为 0。D 的 `external_prefix_cache_hits_total` 增长代表 PD 外部 KV 命中，不能拿来证明 P 的本地 prefix cache 功能正常。

当前 P hybrid cache 元数据：Mamba group block 1536；主 SFA manager block 50688；indexer manager block 251904。日志中的 scheduler LCM 为 **8312832**。当前 `mamba_cache_mode=align`。

源码显示 prefix 查找对齐与 scheduler block、hash block、partial Mamba 选择有关。当前初步定位是 **混合缓存使用过大的整组匹配对齐，导致本轮请求长度内没有实际命中**；仍需在实际 coordinator 上打印或复现关键值确认，不应仅凭参数推导就宣称根因已经修复。FullAttentionManager 有细粒度 hash 查询能力，不能武断认为短于物理 manager page 的前缀一定不能缓存。

### 建议接手步骤

1. 接新权重后按文档参数启动，先记录实际 cache group、LCM、hash block、`cache_hit_alignment`、Mamba mode，再复测冷请求和完全相同的热请求。
2. 检查 cache key、cache salt、模板、token 序列是否一致，以及尾部 Mamba state 是否能正确保存和恢复。
3. 当前 CLI 存在 `--prefix-match-unit`。**P 侧试验 `--prefix-match-unit 768` 是待验证方案，尚未应用**；它可能启用更细粒度匹配，必须验证 main SFA、indexer、KDA state 的一致性，不能只看命中计数。
4. 修复仅放在 `vllm_ascend/` 适配层；如配置即可正确支持，优先使用已支持配置。保留必要回归测试。
5. 先用约 2K 且答案稳定的背景，覆盖 768 interleave 和 1536 Mamba 边界；冷请求、完全重复、同前缀不同问题、D0 到 D3、并发复用逐项验证。之后扩展自然文本长输入，避免只用重复填充文本。
6. 验收同时满足 **实际 hit tokens 大于 0、冷/热逻辑答案一致、KDA 状态未污染、跨 DP 及并发正确**。保存完整请求响应和各阶段指标。

## 8 新 W4A8 权重和全量 GPQA

### 新权重接入

今晚 checkpoint 为 MXFP4 packed 权重，原 metadata 没有 input activation 量化描述。临时通过 `make_w4a8_override.py` 声明动态 MXFP8 activation，复用既有 W4A8_MXFP 路径，原始权重没有重新量化或改写。

新权重到位后，先核对绝对路径、版本、分片数、index、`config.json`、量化描述、tokenizer/chat template，以及 routed/shared expert、attention/KDA 各层 dtype、scale、packing、group size。metadata 和 index 保存 SHA-256；大分片可使用交付方 manifest 核验。

**W4A8 不等于一定是 MXFP4 加 MXFP8**。如果新权重是 ModelSlim INT4/INT8 或带其他量化方案，应选其匹配的既有实现。不能继续无条件套用今晚的 MXFP override。确认 metadata 自洽后移除临时 override，设置新 `MODEL_PATH`，按第 4 节文档值构建下一轮基线，再验证实际 dispatch 和精度。

### 全量 GPQA 验证口径

采用 0.30.0 K3 文档第 7 节的 AISBench 路线，先准备接手环境可访问的评测器和数据集。**当前服务器已有 GSM8K 脚本，尚未准备和跑通 GPQA evaluator；需要在下一轮新增 GPQA 评测配置。**

[GPQA 官方数据集](https://huggingface.co/datasets/Idavidrein/gpqa)区分 `gpqa_main`、`gpqa_diamond`、`gpqa_extended`。无其他业务指定时，以 Main 全部 448 题为主测，Diamond 为附测；若使用业务已有的 Extended 或指定配置，记录实际版本和完整题数。不要拿 Diamond 子集、少量题目或 GSM8K 分数代替“全量 GPQA”。

评测需固定并记录：权重 revision、代码 commit、AISBench revision、数据集 config/revision、选项随机化和 seed、prompt/chat template、few-shot/CoT、thinking 模式、采样参数、最大输出 token、答案提取规则。对照应使用同一 K3.1 模型的可靠参考权重及相同评测协议；今晚长上下文已失败的临时权重不能作为唯一正确答案基准。

验收报告至少包含：总题数、正确数、accuracy、未完成数、HTTP 失败数、截断数、无效答案数、各 DP 覆盖、耗时，以及新 W4A8 相对参考模型的逐题差异和分数差。失败或截断单列并保留，不通过删题抬高分数。阈值依交付权重的参考分数及业务验收口径确定，不能直接套用文档中另一版本 K3 的分数。

Prefix 修复后分别验证冷请求、真实命中和长公共前缀场景。新增特性先做固定小回归集，稳定后重复全量 GPQA，保留每一组合的报告。用户要求逻辑正确，不要求完美格式；GPQA 仍须可靠提取最终选项，无法确定的答案单列。

## 9 叠加 0.30.0 K3 特性

以[版本分支 Kimi K3 文档](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/docs/source/tutorials/models/Kimi-K3.md)及同版本 support matrix 为准。私仓内对应文件为 `docs/source/tutorials/models/Kimi-K3.md`。文档是 K3 的能力基线，迁移到 K3.1 后仍须实测，不代表现有适配自动覆盖。

| 组别 | 需要验证的内容 | 当前 K3.1 状态 |
| --- | --- | --- |
| 基础执行 | W4A8、MRV2、TP/PP/EP/DP、非池化 PD、流式及非流式 | 临时权重短请求通过；最终 W4A8 待测 |
| 缓存正确性 | prefix 冷热、KDA state、chunked prefill、跨物理 block/interleave、DCP | prefix 未通过；长上下文有待解决项 |
| 执行优化 | FULL_DECODE_ONLY、FlashComm1、CPU binding、MegaMoE、shared expert DP、shared expert 多流、MLAPO、recompute scheduler | 部分已配置和冒烟；完整对照及组合待测 |
| 推测解码 | 平台匹配的 DSpark draft、P/D 一致的 speculative config、greedy draft、7 speculative tokens、acceptance 和精度 | 未开启；K3 draft 与 K3.1 的兼容性先确认 |
| 长上下文 | 0.30.0 基本 256K，再到 1M；DCP8 或 A3 DCP16；输入输出总长预算 | 今晚仅 32K 临时配置，长输入逻辑未验收 |
| 池化 PD | 文档第 5.4 节的 MF/MemCache、MetaService、对应 connector 和 layerwise 协议 | 未开启；独立拓扑验收后再叠加 |
| 模型接口 | image、多轮对话、reasoning parser、tool parser 和自动 tool choice | 文本冒烟；其余待测 |
| 混部部署 | 第 5.1 节平台匹配的 mixed P/D 部署及优化组合 | 当前主要验证 PD 分离，mixed 待测 |

这些包含互斥部署形态，应形成**适用平台与组合矩阵**，不能把全部开关堆在一个命令里。PCP/旧 DSA CP 不应写成 MRV2 已验收能力；如继续该方向，单列实际支持边界。EPLB 等未在所选 K3 配置中验证的能力也不能默认为“已开启”。视频不属于当前 K3 文档声明支持的输入范围。

当前非池化 proxy 固定为 `load_balance_proxy_server_example.py`，引用 0.30.0 git blob `0462e9e61594f6965e72c97ff4e9e4495c9ee948`，SHA-256 为 `85b8982948530758be655d3448ff10fc3979e56622221feace560272a81f1469`。其协议为先 P 后 D，转发 P 返回的完整 `kv_transfer_params`。

此前使用 layerwise D-first 协议时缺少 `remote_block_ids`，触发 `pull_scheduler.py` 的 `assert num_external_tokens == 0`；该协议不匹配已定位并解决。池化方案需要其配套协议，但不要为了非池化精度问题再次随意切换 proxy。

## 10 A3 padding 整网及所有特性叠加

目前没有提供新的 A3 集群地址；上述八台均为 950。A3 不具备整网验收结果。

既有源码分析表明 A3 SFA 的相关 query/KV head group 支持集合有限。以单 KV head、96 query heads 为例，TP16 本地为 6，TP8 本地为 12，完整 DCP gather 后为 96。候选 padding 为 **6 到 8、12 到 16、96 到 128**，但应按实际硬件、算子版本、dtype 和 layout 校验。

接手步骤：

1. 在 A3 使用匹配镜像和算子环境，记录真实可见设备数、HCCL 配置及 SFA/量化 SFA 入口。不要照搬 950 的 FP8 cache 或 CCU 配置。
2. 检查 `device/device_op.py` 中已有非量化和 FP8 padding 分支。现有 FP8 补丁面向 950；非量化原补丁主要覆盖 65 至 127 的 group。**本地 6/12 和 A3 量化路径仍需补齐并加 UT。**
3. Padding 按每个 KV group 分别进行，保持 query/key 语义；operator 后裁回原 heads，输出及 softmax 统计在 DCP merge 前恢复一致布局。不能修改模型 head 数伪装适配。
4. 单算子同时验证非量化、A3 支持的 cache 量化类型、LSE、paged layout、prefill/decode 和 graph。特别检查 A3 PA_BSND 与 LSE 的版本限制，以及 return tuple 的维度。
5. 在真实权重整网上验证 TP16、本地 6 heads、DCP16 gathered 96 heads 的文档拓扑；如业务使用 TP8 / DCP8，再覆盖本地 12。必须跑实际 HTTP、四 DP、prefix 命中、长输入输出及全量 GPQA，单算子通过不能替代整网。
6. 按第 9 节相同方法叠加该平台支持的 DSpark、graph、通信、shared expert、MLAPO、池化等组合；对每个兼容组合保留精度和功能报告。

## 11 显存错误记录及优先级

当前长请求压力在 P2，即 `141.61.52.187`，`Worker_PP2_TP0_EP0` 首发：

```text
NPU out of memory. Tried to allocate 1.68 GiB
(NPU 0; 91.75 GiB total capacity; 84.40 GiB already allocated;
84.40 GiB current active; 1.80 GiB free;
84.50 GiB reserved in total by PyTorch).
```

调用路径为 `w4a8_mxfp4.py -> _apply_cann_mega_moe -> cann_ops_transformer.npu_mega_moe`。随后其他 PP rank 报 `Connection closed by peer`、HCCL 内部错误，P API 退出，proxy 返回 500。后续连接错误不能倒过来当成首发根因。

这是实际算子执行中的申请失败；“free 1.80 GiB”大于“申请 1.68 GiB”并不能证明分配一定能成功，涉及同时驻留、allocator、驱动及 workspace。碎片或并发资源压力是待验证因素，不宣称已完全定位。本次没有为该新报错新增生产代码修复；先前 KDA profiling 试验已回退。

更早 64K / 0.95 运行还出现过 `npu_chunk_kda_fwd` 申请 716 MiB 失败，以及其他 PP shape 连锁错误。均保留原记录。按用户要求，新权重可能显著改善显存，先恢复文档参数后复核，把时间优先放在 prefix 和精度。

## 12 现场读取和复测入口

以下为服务器 shell 命令，先检查，不会自动重启服务：

```bash
docker ps --filter name=k31_test_1025
docker exec k31_test_1025 git -C /vllm-workspace/vllm-ascend log -3 --oneline
docker exec k31_test_1025 git -C /vllm-workspace/vllm-ascend status --short
docker exec k31_test_1025 git -C /vllm-workspace/vllm status --short
docker exec k31_test_1025 python /home/wyx/k31_pd_1025/check_status.py
cat /home/wyx/k31_pd_1025/run/model.json
tail -n 100 /home/wyx/k31_pd_1025/logs/model.log
npu-smi info
```

确认本任务相关进程已协调停止、设备资源可用、脚本一致后，模型启动入口如下。P0 先启动，再启动 P1 至 P3，D 四个 rank 协调启动：

```bash
docker exec -d k31_test_1025 bash /home/wyx/k31_pd_1025/start_local.sh model
```

所有模型 ready 后，仅 P0 启动 proxy；若 proxy 已运行，不重复启动：

```bash
docker exec -d k31_test_1025 bash /home/wyx/k31_pd_1025/start_local.sh proxy
```

在 P0 容器重放现有冒烟脚本；每次必须用新 run id，脚本拒绝覆盖已有请求：

```bash
cd /home/wyx/k31_pd_1025/eval
python pd_scenario_check.py --run-id NEW_UNIQUE_RUN_ID --phase smoke
```

其他 phase 为 `gsm`、`long`、`prefix`、`load`、`proxy-load`。这只是现有用例入口，**全量 GPQA、下一轮文档参数和修正后的 prefix oracle 需要接手人补齐**。每次测试先确认脚本中 token 预算与实际启动配置相符。向指定 D 测试时脚本会先请求 P 获取真实 KV metadata，不能直接对 D 发普通 prefill 来替代 PD 验证。

## 13 证据位置和交付要求

P0 宿主机及容器内 `/home/wyx/k31_pd_1025/eval/results` 保存完整请求、raw/parsed 响应、逐题结果和指标：

| 子目录 | 内容 |
| --- | --- |
| `pd-all-dp-32k-094-20261025-r3` | 四 DP 短请求、GSM8K、8213 tokens 长输入、P-only 对照 |
| `pd-long-simple-32k-094-r4` | 约 1K、2K、6K、9K 的 P-only / PD 对照 |
| `pd-prefix-32k-094-r5` | 5 请求 prefix hit 指标及逻辑失败 |
| `pd-load-32k-094-r6` | 定向 32 并发成功，以及后续 proxy 32 并发失败 |
| `pd-long-output-32k-094-r7` | 24K 长输出及 500 的原始响应 |

各节点 `/home/wyx/k31_pd_1025/logs/model.log` 保存服务日志，P0 另有 `proxy.log`。按最新 `ATTEMPT_STARTED` 段阅读，避免把旧失败误认为新配置失败。`run/model.json` 中的 phase 可能滞后于日志，应结合进程存活和 HTTP 状态判断。

交接目录包含源码 bundle、commit 信息、哈希、当前脚本快照和状态证据。后续接手产生的结果也应存入服务器持久目录，并在私仓记录可复现的代码 commit 和验证结论。

每个完成项应交付：代码 commit、实际命令和配置、完整数据集/请求数、各 DP 覆盖、冷/热缓存命中证据、精度及失败明细、功能与组合矩阵。**明天的完成标准是 prefix 实际可用、全量 GPQA 结果明确，再逐步完成 0.30.0 K3 特性和 A3 padding 整网叠加。**
