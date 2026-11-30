自定义码本(codebook) + 混合精度(mixture) + 可学习裁剪(clipping) 量化：

utils:
-- data_utils,py 加载数据集，wikitext和c4
-- eval_utils.py 测量MSE和PPL
-- model_utils.py 加载model和tokenizer
-- checkpoint.py 直接加载已经量化并存储在磁盘的model


quantization:
-- grouping.py 进行权重分组和反分组
-- model_rtn_quant.py 使用uniform量化修改model所有线性层
-- uniform_linear.py 定义uniformlinear类，直接替换线性层
-- uniform.py 实现uniform量化和反量化


