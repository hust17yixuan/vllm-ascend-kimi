# Kimi device 像素归一化验收

## 固定基线

- vLLM-Ascend：`e20c8a885ef0b195125a7346c9fe710c6e4a9dc6`；vLLM：`24420b7a341af37a9bc3186e6fc6062512e0aa58`。
- 模型：Kimi-K3.1-Pro-W4A8，视觉入口 BF16，patch `[P,3,14,14]`。
- CPU reference：部署中的 `KimiK25FusedVisionProcessor`，包括 Numba patchify 与查表的融合循环，不用临时 NumPy 实现替代性能基线。
- 数据：MMMU/MMMU_Pro，`standard (10 options)`，test 1730 题、2015 图；revision `0d7426df4ccb3d8704a992fe6850abee7c262127`，fingerprint `f99ce0f97a27c93f`。
- 输出/原始 profile：`D:/Kimi-K3.1/kimi-pixel-norm-20261110/`。
- NPU 测试：80.5.17.121 的独立实验目录；运行前记录实际设备占用。其他进程活动造成干扰时，该轮不能作为正式验收结果。

## 正确性硬门槛

1. 256 像素值 × RGB 的全部表项逐位一致；分别验证 BF16、FP16、FP32。
2. 使用不同通道系数，覆盖 padding、尾块、跨 patch/图片边界、空输入和非法参数。
3. 1730 题全部图片通过 CPU/device 两条真实预处理链，进入 patch projection 的 shape、dtype、整数视图逐位相同，mismatch 必须为 0。
4. 验证设备迁移、dtype 迁移、非持久 buffer、图捕获与 replay；不能在加载 checkpoint 时覆盖查找表，不能把 BF16 表恢复为 FP32 原表。
5. 模型接入开启时只做一次归一化，关闭时保持 CPU 路径；全量像素一致性不能冒充已完成整网准确率测试。

## 性能硬门槛

预先固定并发 C=1（低）、16（中）、128（超高）。并发指同时在途的图片请求，不能用一个大 tensor 的 batch size 冒充并发。使用相同样本顺序、CPU worker/thread 预算和设备，先预热两个分支，排除 JIT 编译。

主要比较区间为已解码 RGB 图片进入真实 processor 到 NPU 上的 BF16 patch tensor 就绪，包含 resize/pad/patchify、归一化、必要 CPU dtype 转换和 H2D；同时单列从压缩图片解码开始的总耗时，避免只展示有利局部。

- 每档完整回放1730题，至少3对交替 A/B 顺序的测量；保留逐请求开始/结束时间和错误。
- 三档分别满足：吞吐提升至少5%，p50/p95时延降低至少5%，p99不劣化，0错误/OOM；不能用三档平均值掩盖某一档退化。
- 报告成对重复的分布/置信区间；改善小于波动时判为未证实，不宣称通过。
- 同时给出按真实 patch 数分位数和多图请求分组的结果；超高并发包括排队时间。
- 单算子报告纯设备时间、host launch、H2D 分项；计时用 graph/profiler 排除 Python 发射空隙，正常调用耗时另报。带 profiler 的运行不能直接混入吞吐验收。
- 整网 TTFT/吞吐是另一级验证。图片流水线通过不能表述成完整语言模型服务在三档并发通过；整网测试必须保持生成长度、调度、缓存、采样参数一致。

## 硬件效率证据

- 本算子是查表搬运，浮点 FLOPs 为0，MFU不适合作为主验收指标；不为制造高MFU而增加无用计算。
- 报告 kernel duration、有效字节/秒、MTE2/MTE3和Vector时间比例、UB/外存带宽、核心负载与流水重叠；区分采集值和估算值。
- BF16逻辑最少流量为每元素读1B、写2B，另有各核查表加载。有效带宽按明确分母计算，不能和双向物理HBM带宽混用。
- 用相同设备、shape、dtype的copy/cast对照建立可达下限；大shape目标达到该对照有效带宽的70%以上，小shape主要看是否接近启动下限。
- MTE2忙碌率高不自动代表高效；需要结合带宽和持续时间判断是有效搬运还是等待/重复读取。
- 新kernel只发一次调用，不生成全量int64索引中间tensor；必要时以更高效的片上查表实现替换原型。

## 判定

上述为实验前的验收标准，不是现有成绩。任何一档不通过就继续定位；若受当前CPU融合实现或启动下限限制，应明确报告未通过，不能改计时边界或删掉慢shape后宣布达标。
