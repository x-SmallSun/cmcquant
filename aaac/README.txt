AAAC 实验接口（论文参考实现）

依据：AAAC: Activation-Aware Adaptive Codebooks for 4-bit LLM Weight Quantization
Beshr IslamBouli, David Jin；arXiv 2605.08692v2。
论文与算法：https://arxiv.org/html/2605.08692v2
截至本次查询2026-11-27，没有找到可核实的作者官方实现仓库；本目录不是作者官方代码。

实现内容
每个Linear学习两套共享的16中心标量码本。
用原始浮点模型输入的逐列激活能量作为重要性，不使用本项目的梯度评分、可学习裁剪或GPTQ反馈。
原始列顺序每行分组归一化，每个selection_size小组选择激活加权误差较低的码本。
两套表从全量归一化权重的完整范围分位数与半步偏移分位数初始化。
按Algorithm 1交替选择组码本、执行激活能量加权Lloyd更新；空簇保留原中心。
最终先将表舍入BF16，再重新选择和编码。

文件
quantizer.py：权重量化、显式状态返回、decode_aaac_state。
model_quant.py：量化模型接口quantize_model_aaac。
_common.py：AAAC/CMPQ共用的校验与浮点通路统计，不包含另一方法的量化规则。
experiments/aaac/prepare.py：准备接口，只记录统计；可显式保存模型。
experiments/aaac/run.py：在内存准备后计算最终PPL，或读取已保存模型。
experiments/aaac/experiment.py：两个新实验共用的独立入口流程，不修改已有utils方法注册。

显式算法参数
--n-bit：仅4，使用16中心的INT4布局参考版本。
--group-size：默认128；所有Linear输入列数须整除该值。
--selection-size：默认16，必须整除group-size；可选128与尺度组对齐。
--outer-iters：默认3。
--inner-iters：默认10。
--row-chunk-size：默认64，控制临时工作区。
--scale-dtype：默认float16；也可显式选择bfloat16或float32。

复现边界
论文未提供完整可执行INT4尺度计算规则，本参考实现明确采用每组absmax并舍入到scale-dtype。
本版本没有提供NVFP4/FP8硬件格式或融合CUDA内核，不将g=16称为原生NVFP4复现。
默认模型是浮点模拟量化：直接将反量化后的权重写回原Linear，便于与现有PPL接口比较。
storage=dequantized_float、packed=false如实记录；不能将此模型文件大小或运行速度当作论文压缩格式性能。
底层return_state=True可返回未打包codes、BF16表、尺度和选择位，用decode_aaac_state验证重建。
selection_size=group_size时，底层状态将表选择位放到尺度符号位；否则单独记录选择向量。
底层状态的codes为uint8索引，并非实际4-bit位打包。

模型与数据
支持项目已有的Llama、Qwen2与OPT decoder结构。
前向统计保留原始浮点前缀，不让之前的量化误差污染本方法的校准统计。
默认校准4条、每条2048 token，和论文的样本数/长度设置对应；数据文件显式传入。
论文校准用C4，若传入WikiText训练集即为本项目的数据配置，应在比较时保留该区别。
PPL默认窗口4096，遵守项目要求；论文WikiText评测窗口为2048。
OPT等上下文不足4096时返回skipped_context_limit，不修改模型位置编码。

入口契约
--model或--prepared-model二选一。
从原始模型量化须提供--calib-files；run还须提供--eval-files。
--output-dir显式传入；默认仅保存config.json、calibration_data.json、quantization.json及summary.json。
run额外保存metrics.json，只计算最终量化模型的PPL，没有baseline/reference或自动对比。
只有--save-model会写output-dir/model；保存的是HF可加载的浮点模拟量化模型。
保存后--prepared-model可直接评测，不重新量化。
--dtype auto、--device cuda:0、--cpu-threads 4、--seed 0、--batch-size 1为通用默认值。
--calib-augment默认none，保留原始校准数据；--sampling默认为concat。

验证
CPU独立逐项Algorithm-1核对、全量分位数、BF16舍入、S=g与S<g状态重建通过。
FP16/BF16/FP32、零权重和零激活等边界检查通过。
Llama/Qwen2/OPT两block测试、浮点统计来源检查通过。
真实本地parquet/分词器prepare/run、随机小模型PPL、显式保存/恢复通过。
没有启动真实模型量化或GPU PPL实验。
