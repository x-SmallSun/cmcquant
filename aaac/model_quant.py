"""AAAC原始浮点激活统计、逐Linear量化；本模块不保存模型或计算PPL。"""

from aaac._common import quantize_forward_model
from aaac.quantizer import quantize_weight_aaac, validate_options
from utils.block_utils import decoder_blocks
import torch.nn as nn


def quantize_model_aaac(model, calibration_ids, *, device='cuda:0', batch_size=1,
                        n_bits=4, group_size=128, selection_size=16, outer_iters=3,
                        inner_iters=10, row_chunk_size=64, scale_dtype='float16', show_progress=True):
    validate_options(n_bits,group_size,selection_size,outer_iters,inner_iters,row_chunk_size,scale_dtype)
    _,blocks = decoder_blocks(model)
    for block in blocks:
        for layer in block.modules():
            if isinstance(layer,nn.Linear) and layer.in_features%group_size:
                raise ValueError('至少一个Linear输入列数不能整除AAAC group_size。')
    options = dict(n_bits=n_bits,group_size=group_size,selection_size=selection_size,
        outer_iters=outer_iters,inner_iters=inner_iters,row_chunk_size=row_chunk_size,scale_dtype=scale_dtype)
    result,report = quantize_forward_model(model,calibration_ids,
        lambda weight,energy:quantize_weight_aaac(weight,energy,**options),method='aaac',
        device=device,batch_size=batch_size,show_progress=show_progress)
    report.update({'n_bit':4,'paper_url':'https://arxiv.org/html/2605.08692v2',**options})
    return result,report
