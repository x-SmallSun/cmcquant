"""通用逐样本 CE 梯度平方统计；不与列重要性启发式混用。"""

import math
import time

import torch
import torch.nn.functional as F

from utils.model_utils import iter_quantizable_linears


@torch.enable_grad()
def collect_empirical_fisher(model, calibration_ids, *, device="cuda:0",
                             loss_scale=None, show_progress=True):
    """
    返回 {完整 Linear 名: CPU FP32 E_sample[(dCE_sample/dW)**2]} 和统计。

    每次反向只使用一个序列；先平方再跨样本平均，不是平均梯度的平方。
    不更新模型权重。统计矩阵在 CPU，约需 4 字节/目标权重；不写入磁盘。
    当前权重梯度累计完立即转存并释放，避免长期占用全模型 GPU 梯度。
    模型留在 device，参数 requires_grad 与各模块原有 training 模式会恢复。
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Fisher 采集必须在 inference_mode 外执行。")
    if (calibration_ids.ndim != 2 or calibration_ids.dtype != torch.long
            or calibration_ids.shape[0] < 1 or calibration_ids.shape[1] < 2):
        raise ValueError("校准 token 应为 [nsamples, seqlen>=2] 的 long Tensor。")
    if getattr(model, "is_gradient_checkpointing", False):
        raise ValueError("请先关闭 gradient checkpointing。")
    targets = list(iter_quantizable_linears(model))
    if not targets or len({id(layer.weight) for _, layer in targets}) != len(targets):
        raise ValueError("目标 Linear 必须非空且不能共享同一权重 Parameter。")
    if any(layer.weight.grad is not None for _, layer in targets):
        raise ValueError("目标权重已有梯度，请先清空。")
    if any(not hasattr(layer.weight, "register_post_accumulate_grad_hook") for _, layer in targets):
        raise RuntimeError("需要 PyTorch 2.1 或以上版本。")
    if loss_scale is None:
        loss_scale = 128.0 if any(layer.weight.dtype == torch.float16 for _, layer in targets) else 1.0
    if not math.isfinite(loss_scale) or loss_scale <= 0:
        raise ValueError("loss_scale 必须为正有限数。")

    fisher = {name: torch.zeros(layer.weight.shape, device="cpu", dtype=torch.float32)
              for name, layer in targets}
    count = {name: 0 for name, _ in targets}
    byte_count = sum(value.numel() * value.element_size() for value in fisher.values())
    if show_progress:
        print(f"Fisher CPU 统计矩阵：{byte_count / 1024**3:.3f} GiB", flush=True)
    parameters = list(model.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    modes = [(module, module.training) for module in model.modules()]
    handles, losses = [], []
    started = time.perf_counter()

    def observer(name):
        @torch.no_grad()
        def hook(parameter):
            gradient = parameter.grad
            try:
                for start in range(0, parameter.shape[0], 256):
                    values = gradient[start:start + 256].detach().float() / loss_scale
                    if not torch.isfinite(values).all().item():
                        raise FloatingPointError(f"{name}: 梯度包含 NaN/Inf。")
                    fisher[name][start:start + 256].add_(values.square().cpu())
                count[name] += 1
            finally:
                parameter.grad = None
        return hook

    try:
        model.to(device=device)
        model.eval()
        model.requires_grad_(False)
        for name, layer in targets:
            layer.weight.requires_grad_(True)
            handles.append(layer.weight.register_post_accumulate_grad_hook(observer(name)))
        for index, row in enumerate(calibration_ids):
            ids = row[None].to(model.get_input_embeddings().weight.device)
            outputs = model(input_ids=ids, use_cache=False, return_dict=True,
                            output_hidden_states=False, output_attentions=False)
            logits = outputs.logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                   ids[:, 1:].reshape(-1), reduction="mean")
            if not torch.isfinite(loss).item():
                raise FloatingPointError("校准 CE 包含 NaN/Inf。")
            losses.append(loss.item())
            (loss * loss_scale).backward()
            if any(value != index + 1 for value in count.values()):
                raise RuntimeError("目标 Linear 未对每个校准序列产生一次完整梯度。")
            if show_progress:
                print(f"Fisher [{index+1}/{len(calibration_ids)}] CE={losses[-1]:.6f}", flush=True)
            del ids, outputs, logits, loss
    finally:
        for handle in handles:
            handle.remove()
        for _, layer in targets:
            layer.weight.grad = None
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)
        for module, training in modes:
            module.training = training
    for value in fisher.values():
        value.div_(len(calibration_ids))
    return fisher, {
        "formula": "mean_sample((d mean_next_token_CE_sample / dW)^2)",
        "num_sequences": len(calibration_ids), "seqlen": calibration_ids.shape[1],
        "num_linear_layers": len(targets), "loss_scale": float(loss_scale),
        "storage_device": "cpu", "storage_dtype": "torch.float32",
        "statistic_gib": byte_count / 1024**3,
        "mean_calibration_ce": sum(losses) / len(losses),
        "collection_seconds": time.perf_counter() - started,
    }
