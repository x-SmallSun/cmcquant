"""通用 decoder block 输入缓存与逐块前向；不依赖具体量化方法。"""

from contextlib import contextmanager

import torch
import torch.nn as nn


def decoder_blocks(model):
    for path in ("model.layers", "model.decoder.layers"):
        try:
            blocks = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(blocks, nn.ModuleList) and len(blocks):
            return path, blocks
    raise ValueError("当前支持 Llama、Qwen2、OPT 的 decoder blocks。")


def map_tensors(value, function):
    if isinstance(value, torch.Tensor):
        return function(value)
    if isinstance(value, tuple):
        return tuple(map_tensors(item, function) for item in value)
    if isinstance(value, list):
        return [map_tensors(item, function) for item in value]
    if isinstance(value, dict):
        return {key: map_tensors(item, function) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"不支持缓存的前向参数类型：{type(value).__name__}")


def cpu_cache(value):
    return map_tensors(value, lambda tensor: tensor.detach().to(device="cpu", copy=True))


def hidden_output(output):
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor) or not output.is_floating_point():
        raise TypeError("block 必须返回浮点隐藏状态 Tensor 或以其为首项的 tuple/list。")
    return output


def forward_block(block, batch, device):
    moved = map_tensors(batch, lambda tensor: tensor.to(device=device, copy=True))
    return hidden_output(block(*moved["args"], **moved["kwargs"]))


@torch.no_grad()
def propagate_block(block, batches, device):
    result = []
    for batch in batches:
        hidden = cpu_cache(forward_block(block, batch, device))
        args, kwargs = batch["args"], dict(batch["kwargs"])
        if args:
            args = (hidden,) + args[1:]
        else:
            kwargs["hidden_states"] = hidden
        result.append({"args": args, "kwargs": kwargs})
    return result


@torch.no_grad()
def capture_first_block_inputs(model, calibration_ids, *, batch_size=1):
    if (not isinstance(calibration_ids, torch.Tensor) or calibration_ids.ndim != 2
            or calibration_ids.dtype != torch.long or calibration_ids.numel() == 0):
        raise ValueError("calibration_ids 应是非空二维 long Tensor。")
    if batch_size < 1:
        raise ValueError("batch_size 必须为正整数。")
    _, blocks = decoder_blocks(model)
    cached = []

    class Captured(Exception):
        pass

    def hook(module, args, kwargs):
        for key in ("past_key_value", "past_key_values"):
            if kwargs.get(key) is not None:
                raise ValueError("校准输入不能包含已有 KV cache。")
        cached.append(cpu_cache({"args": args, "kwargs": kwargs}))
        raise Captured()

    model.eval()
    handle = blocks[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        device = model.get_input_embeddings().weight.device
        for start in range(0, len(calibration_ids), batch_size):
            try:
                model(input_ids=calibration_ids[start:start + batch_size].to(device),
                      use_cache=False)
            except Captured:
                pass
            else:
                raise RuntimeError("没有捕获到首个 block 的输入。")
    finally:
        handle.remove()
    return cached


@contextmanager
def disable_tf32():
    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        torch.backends.cudnn.allow_tf32 = previous_cudnn
