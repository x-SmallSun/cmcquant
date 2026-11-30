"""逐 Transformer block 执行 GPTQ；前缀量化输出传递到后续 block。"""

import time

import torch
import torch.nn as nn

from gptq.quantizer import GPTQLinearQuantizer
from utils.block_utils import (capture_first_block_inputs, decoder_blocks,
                               disable_tf32, forward_block, propagate_block)


def _sequential_groups(block, true_sequential):
    names = [name for name, layer in block.named_modules() if name and isinstance(layer, nn.Linear)]
    if not true_sequential:
        return [names]
    if hasattr(block, "mlp"):
        groups = [["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
                  ["self_attn.o_proj"], ["mlp.up_proj", "mlp.gate_proj"], ["mlp.down_proj"]]
    elif hasattr(block, "fc1"):
        groups = [["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
                  ["self_attn.out_proj"], ["fc1"], ["fc2"]]
    else:
        raise ValueError("该 block 未定义 true-sequential 分组；可显式关闭该选项。")
    if set(names) != {name for group in groups for name in group}:
        raise ValueError("发现预期外的 Linear；请核对模型结构。")
    return groups


@torch.no_grad()
def quantize_model_gptq(
    model, calibration_ids, *, device="cuda:0", batch_size=1,
    n_bits=4, group_size=128, block_size=128, damp_percent=0.01,
    act_order=False, symmetric=False, true_sequential=True, show_progress=True,
):
    """原地量化 decoder Linear，返回 (CPU 模型, JSON 报告)，不保存模型。"""
    model.to(device="cpu")
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = False
    path, blocks = decoder_blocks(model)
    plans = [_sequential_groups(block, true_sequential) for block in blocks]
    batches = capture_first_block_inputs(model, calibration_ids, batch_size=batch_size)
    started = time.perf_counter()
    reports = []
    with disable_tf32():
        for index, block in enumerate(blocks):
            block.to(device=device)
            layers = {}
            try:
                for names in plans[index]:
                    quantizers = {name: GPTQLinearQuantizer(block.get_submodule(name)) for name in names}
                    handles = []
                    try:
                        for name, quantizer in quantizers.items():
                            handle = block.get_submodule(name).register_forward_pre_hook(
                                lambda module, args, observer=quantizer: observer.add_batch(args[0]))
                            handles.append(handle)
                        for batch in batches:
                            forward_block(block, batch, device)
                    finally:
                        for handle in handles:
                            handle.remove()
                    try:
                        for name, quantizer in quantizers.items():
                            layers[name] = quantizer.quantize_(
                                n_bits=n_bits, group_size=group_size, block_size=block_size,
                                damp_percent=damp_percent, act_order=act_order, symmetric=symmetric)
                            quantizer.free()
                            if show_progress:
                                print(f"GPTQ [{index+1}/{len(blocks)}] {name}", flush=True)
                    finally:
                        for quantizer in quantizers.values():
                            quantizer.free()
                    del quantizers
                batches = propagate_block(block, batches, device)
                reports.append({"name": f"{path}.{index}", "layers": layers,
                                "sequential_groups": plans[index]})
            finally:
                block.to(device="cpu")
    return model, {
        "method": "gptq", "n_bit": n_bits, "group_size": group_size,
        "block_size": block_size, "damp_percent": damp_percent, "act_order": act_order,
        "symmetric": symmetric, "true_sequential": true_sequential,
        "input_shape": list(calibration_ids.shape), "batch_size": batch_size,
        "student_propagation": "quantized_prefix_outputs",
        "quantized_linear_layers": sum(len(item["layers"]) for item in reports),
        "quantization_seconds": time.perf_counter() - started,
        "storage": "dequantized_float", "packed": False, "blocks": reports,
        "algorithm_reference": "https://github.com/IST-DASLab/gptq",
    }
