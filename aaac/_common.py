"""AAAC/CMPQ参考实现共用的只读校验和原始浮点通路激活统计。"""

import time
from numbers import Integral

import torch
import torch.nn as nn

from utils.block_utils import capture_first_block_inputs, decoder_blocks, disable_tf32, propagate_block


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name}应为正整数。")
    return int(value)


def validate_weight_energy(weight, input_energy):
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 2 or not weight.numel()
            or not weight.is_floating_point() or weight.device.type not in ('cpu', 'cuda')):
        raise ValueError('weight应为CPU/CUDA非空二维浮点Tensor。')
    values = weight.detach().float()
    if not torch.isfinite(values).all().item():
        raise ValueError('weight转为FP32后含NaN/Inf。')
    energy = torch.as_tensor(input_energy, device=weight.device, dtype=torch.float64).detach()
    if (energy.ndim != 1 or energy.numel() != weight.shape[1]
            or not torch.isfinite(energy).all().item() or (energy < 0).any().item()):
        raise ValueError('input_energy应为每个输入列一个有限非负二阶统计值。')
    return values, energy


@torch.no_grad()
def quantize_forward_model(model, calibration_ids, quantize_weight, *, method,
                           device='cuda:0', batch_size=1, show_progress=True):
    """先缓存干净block输出和各Linear输入能量，再修改该block；不执行反向或PPL。"""
    positive_int(batch_size, 'batch_size')
    if (not isinstance(calibration_ids, torch.Tensor) or calibration_ids.ndim != 2
            or calibration_ids.dtype != torch.long or not calibration_ids.numel()):
        raise ValueError('calibration_ids应为非空二维long Tensor。')
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('仅支持CPU/CUDA。')
    path, blocks = decoder_blocks(model)
    plans = [[(name, layer) for name, layer in block.named_modules()
              if name and isinstance(layer, nn.Linear)] for block in blocks]
    if any(not plan for plan in plans):
        raise ValueError('每个decoder block应含有普通Linear。')
    model.to(device='cpu')
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = False
    started = time.perf_counter()
    batches = capture_first_block_inputs(model, calibration_ids, batch_size=batch_size)
    reports = []
    with disable_tf32():
        for index, (block, targets) in enumerate(zip(blocks, plans)):
            block.to(device=device)
            stats = {name: {'energy': torch.zeros(layer.in_features, dtype=torch.float64),
                            'tokens': 0, 'calls': 0} for name, layer in targets}
            handles = []
            def observer(name):
                def hook(layer, args):
                    values = args[0].detach().reshape(-1, layer.in_features).float()
                    if not torch.isfinite(values).all().item():
                        raise FloatingPointError(f'{name}:校准激活含NaN/Inf。')
                    state = stats[name]
                    state['energy'] += values.square().sum(dim=0, dtype=torch.float64).cpu()
                    state['tokens'] += values.shape[0]
                    state['calls'] += 1
                return hook
            try:
                try:
                    for name, layer in targets:
                        handles.append(layer.register_forward_pre_hook(observer(name)))
                    # 保存原始浮点通路输出；修改本block后不再运行它来生成下一个block的统计输入。
                    next_batches = propagate_block(block, batches, device)
                finally:
                    for handle in handles:
                        handle.remove()
                layers = {}
                for name, layer in targets:
                    state = stats[name]
                    if state['calls'] != len(batches) or state['tokens'] < 1:
                        raise ValueError(f'{name}:每个校准批次应调用Linear一次。')
                    quantized, info = quantize_weight(layer.weight, state['energy'])
                    layer.weight.copy_(quantized)
                    layers[name] = {**info, 'num_input_tokens': state['tokens'],
                                    'activation_source': 'original_float_model'}
                    if show_progress:
                        print(f'{method.upper()} [{index+1}/{len(blocks)}] {name}', flush=True)
                reports.append({'name': f'{path}.{index}', 'layers': layers})
                batches = next_batches
            finally:
                block.to(device='cpu')
    return model, {'method': method, 'implementation': 'paper_reference',
        'input_shape': list(calibration_ids.shape), 'batch_size': int(batch_size),
        'activation_statistics_source': 'original_float_model', 'backpropagation': False,
        'quantized_linear_layers': sum(len(item['layers']) for item in reports),
        'storage': 'dequantized_float', 'packed': False, 'blocks': reports,
        'quantization_seconds': time.perf_counter()-started}
