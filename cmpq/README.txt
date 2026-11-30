CMPQ 实验接口（论文参考实现）

依据：Adapting to Any Bit-Width: Channel-Wise Mixed-Precision Quantization for LLMs
Zihan Chen, Bike Xie, Jundong Li, Cong Shen；arXiv 2410.13056v4（2026-06）。
论文与算法：https://arxiv.org/html/2410.13056v4
截至本次查询2026-11-27，没有找到可核实的作者官方实现仓库；本目录不是作者官方代码。

实现内容
PyTorch weight[out,in]的输入列，对应论文W[in,out]的通道行，避免混淆输出行与输入通道。
从原始浮点模型收集逐输入通道激活L2范数。
按Algorithm 1选择2/3/4-bit，支持[2,4]范围的目标平均位宽。
每个输入通道独立使用一套非均匀K-means码本；没有横向128分组或本项目的码本共享规则。
先保护激活范数最高的0.45%输入列，再做首次量化。
按首次量化绝对误差，保护额外0.05%的逐元素权重。
两类离群值不参与最终K-means拟合，重新拟合后恢复其FP16值。
量化过程不依赖梯度、Fisher、GPTQ反馈或可学习裁剪。

文件与依赖
quantizer.py：allocate_channel_bits、quantize_weight_cmpq、decode_cmpq_state。
model_quant.py：quantize_model_cmpq。
experiments/cmpq/prepare.py、run.py：独立的实验入口。
两个新方法共用aaac/_common.py及experiments/aaac/experiment.py的统计/入口工具；
因此这两个新目录应一起保留。这些工具不调用AAAC量化器来实现CMPQ。
现有实验或utils文件未改动。

显式算法参数
--n-bit或--average-bits：同一参数，默认3.0，接受[2,4]的小数。
--max-iters：默认50。
--tol：默认1e-5，K-means最大中心位移收敛阈值。
--channel-batch-size：默认64，多个输入通道在GPU/CPU并行求解，降低逐通道Python开销。
--activation-outlier-fraction：默认0.0045，是比例而非百分数。
--quantization-outlier-fraction：默认0.0005，是比例而非百分数。
离群值两类可独立设为0，便于后续消融。

复现边界与确定性约定
没有作者代码可核实，论文也未指定K-means初始化的完整细节。
本实现逐通道以确定性的中点分位数初始化，空簇保留原中心。
原生2/4-bit端点明确采用统一位宽，修正严格分位数端点可能残留一个3-bit通道的歧义。
内部小数位宽按论文严格分位数不等式分配，3-bit用最低/最高1%分位数。
分数相同可能使实际平均位宽偏离目标，quantization.json记录实际列位宽及平均值。
离群值数量向下取整，不超过请求比例；同分时按原列号或平铺权重位置稳定选择。
底层return_state=True可返回未打包索引、逐通道表、列位宽和离群值，支持decode_cmpq_state。
默认模型直接存放重建浮点权重，storage=dequantized_float、packed=false，不是论文的低位宽/CSR部署内核。
regular_plus_outlier_value_bpw仅统计权重索引和离群值数值，不包含码本、稀疏位置及元数据开销。
不要将该数值当作真实模型文件压缩率或推理速度。

模型与数据
支持项目已有Llama、Qwen2和OPT decoder。
校准统计始终来自原始浮点前缀，先保存当前block干净输出再修改其权重。
默认128条校准序列、每条2048 token；数据路径显式传入，论文使用C4校准。
PPL默认4096，遵守项目要求；上下文不足的模型返回skipped_context_limit。
--calib-augment默认none，不自动生成额外校准数据。

入口契约
--model与--prepared-model二选一；原始模型须传--calib-files，run还须传--eval-files。
--output-dir显式传入，默认只保存JSON，run只评测最终量化模型，不计算baseline或reference。
只有--save-model写output-dir/model；之后--prepared-model可直接加载评测。
默认dtype auto、device cuda:0、cpu-threads 4、seed 0、batch-size 1、sampling concat。
prepared模型保存和读取使用原HF架构，无须额外修改推理模型类。

验证
CPU验证小数位宽、输入列方向、两类离群点集合、排除离群点后的重新拟合及FP16恢复。
FP16/BF16/FP32和常数权重的量化/状态解码通过。
Llama/Qwen2/OPT两block前向与原始浮点统计来源检查通过。
真实本地parquet/分词器的prepare/run、随机小模型PPL和显式保存/恢复通过。
没有运行真实模型量化或GPU PPL。
