"""CMPQ原始浮点输入激活统计、双离群值保护和通道混合精度量化。"""

from aaac._common import quantize_forward_model
from cmpq.quantizer import quantize_weight_cmpq, validate_options


def quantize_model_cmpq(model,calibration_ids,*,device='cuda:0',batch_size=1,average_bits=3.0,
                        max_iters=50,tol=1e-5,channel_batch_size=64,
                        activation_outlier_fraction=.0045,quantization_outlier_fraction=.0005,
                        show_progress=True):
    validate_options(average_bits,max_iters,tol,channel_batch_size,activation_outlier_fraction,quantization_outlier_fraction)
    options=dict(average_bits=average_bits,max_iters=max_iters,tol=tol,channel_batch_size=channel_batch_size,
        activation_outlier_fraction=activation_outlier_fraction,quantization_outlier_fraction=quantization_outlier_fraction)
    result,report=quantize_forward_model(model,calibration_ids,
        lambda weight,energy:quantize_weight_cmpq(weight,energy,**options),method='cmpq',
        device=device,batch_size=batch_size,show_progress=show_progress)
    reports=[layer for block in report['blocks'] for layer in block['layers'].values()]
    count=sum(layer['weight_shape'][0]*layer['weight_shape'][1] for layer in reports)
    regular_count=sum(layer['regular_weight_count'] for layer in reports)
    regular_bits=sum(layer['regular_index_bits'] for layer in reports)
    outliers=sum(layer['total_outlier_weights'] for layer in reports)
    report.update({'n_bit':float(average_bits),'paper_url':'https://arxiv.org/html/2410.13056v4',**options,
        'average_regular_weight_bits':regular_bits/regular_count if regular_count else None,
        'actual_outlier_fraction':outliers/count,'regular_plus_outlier_value_bpw':(regular_bits+16*outliers)/count})
    return result,report
