"""原始浮点模型的列统计、可选评分与可复用统计缓存；不执行量化/PPL。"""

import json
import math
import time
from numbers import Integral
from pathlib import Path

import torch
import torch.nn.functional as F

from ours.score_methods import (FORMULAS, STATISTIC_FIELDS, compute_column_scores_from_statistics,
                                validate_score_parameters, score_parameter_metadata)
from utils.model_utils import iter_quantizable_linears


def _targets(model):
    result = list(iter_quantizable_linears(model))
    if not result or len({id(layer.weight) for _, layer in result}) != len(result):
        raise ValueError("目标 Linear 应非空，且不能共享权重 Parameter。")
    return result


def _score_reports(model, layers, *, method, seed, hessian_alpha=None, score_power=None):
    parameters = score_parameter_metadata(method, hessian_alpha, score_power=score_power)
    targets = _targets(model)
    if set(layers) != {name for name, _ in targets}:
        raise ValueError("统计缓存必须恰好覆盖全部 decoder Linear，不能缺层或混入其它模型层。")
    scores, reports = {}, {}
    for name, layer in targets:
        item = layers[name]
        if item["weight_name"] != name+".weight" or item["shape"] != list(layer.weight.shape):
            raise ValueError(f"{name}: 缓存层名或权重形状与模型不同。")
        scores[name] = compute_column_scores_from_statistics(
            item, method=method, num_columns=layer.in_features, seed=seed, layer_name=name,
            hessian_alpha=hessian_alpha, score_power=score_power)
        raw = {key: value for key, value in item.items() if key not in
               ("score_method", "score_parameters", "column_statistics")}
        reports[name] = {**raw, "score_method": method,
                         "column_statistics": {"mean_score": scores[name].tolist()}}
        if parameters:
            reports[name]["score_parameters"] = dict(parameters)
    return scores, reports


def scores_from_column_statistics(model, layers, *, method="hybrid", seed=0, hessian_alpha=None, score_power=None):
    """从已收集的原始向量生成另一种评分；不执行前向/反向。"""
    validate_score_parameters(method, hessian_alpha, score_power=score_power)
    scores, reports = _score_reports(model, layers, method=method, seed=seed,
                                    hessian_alpha=hessian_alpha, score_power=score_power)
    return scores, reports_info(reports, method, seed, source="cached_column_statistics",
                               hessian_alpha=hessian_alpha, score_power=score_power)


def reports_info(layers, method, seed, *, source, hessian_alpha=None, score_power=None):
    parameters = score_parameter_metadata(method, hessian_alpha, score_power=score_power)
    report = {"method": source, "score_method": method, "formula": FORMULAS[method],
              "score_seed": int(seed), "num_linear_layers": len(layers), "layers": layers}
    if parameters:
        report["score_parameters"] = parameters
    return report


def load_model_column_statistics(model, directories, *, expected_context=None):
    """
    读取 layers/*.json 的原始列统计，不把 mean_score 当作另一种评分。
    expected_context 校验 source_model、dtype、calibration_input_ids_sha256。
    支持旧版仅含输入二阶矩/绝对梯度的缓存；缺 Fisher 等统计时由评分接口明确报错。
    """
    if isinstance(directories, (str, Path)):
        directories = [directories]
    layers, sources = {}, []
    for directory in directories:
        root = Path(directory).expanduser().resolve()
        files = sorted((root/"layers").glob("*.json"))
        if not files:
            raise FileNotFoundError(f"未找到原始统计：{root/'layers'}")
        config = json.loads((root/"config.json").read_text(encoding="utf-8")) if (root/"config.json").is_file() else {}
        if expected_context is not None:
            for field in ("source_model", "dtype", "calibration_input_ids_sha256"):
                if field not in config or field not in expected_context:
                    raise ValueError(f"{root}: 缺少缓存来源 {field}，请用 --score-only 生成可验证的统计缓存。")
                saved, expected = config[field], expected_context[field]
                if field == "source_model":
                    saved = str(Path(saved).expanduser().resolve())
                    expected = str(Path(expected).expanduser().resolve())
                if saved != expected:
                    raise ValueError(f"{root}: {field} 与当前模型/校准配置不一致。")
            if ("attn_implementation" in config and "attn_implementation" in expected_context
                    and config["attn_implementation"] != expected_context["attn_implementation"]):
                raise ValueError(f"{root}: attention 实现与统计缓存不同。")
        for path in files:
            item = json.loads(path.read_text(encoding="utf-8"))
            weight_name = item.get("weight_name")
            if not isinstance(weight_name, str) or not weight_name.endswith(".weight"):
                raise ValueError(f"无效的统计层名：{path}")
            name = weight_name.removesuffix(".weight")
            if name in layers:
                raise ValueError(f"重复层统计：{name}")
            layers[name] = item
        sources.append(str(root))
    targets = _targets(model)
    if set(layers) != {name for name, _ in targets}:
        raise ValueError("原始统计不完整或有多余层；请提供全部 block 的同一组统计。")
    for name, layer in targets:
        if layers[name].get("shape") != list(layer.weight.shape):
            raise ValueError(f"{name}: 缓存 shape 与当前模型不同。")
    return layers, {"statistics_directories": sources, "context_validated": expected_context is not None}


@torch.enable_grad()
def collect_model_column_scores(
    model, calibration_ids, *, device="cuda:0", loss_scale=None,
    gradient_row_chunk=256, show_progress=True, method="hybrid", seed=0, collect_all=False,
    hessian_alpha=None, score_power=None,
):
    """
    默认 hybrid 保留原先 E[x_j²] × E_sample,row[|dCE/dW_ij|] 的定义。
    hessian_fisher使用归一化输入二阶矩与归一化梯度平方统计的凸组合，须显式提供a∈[0,0.5]。
    hessian_gradient改用归一化绝对梯度统计；相同a约束，不改变原hybrid乘法定义。
    gradient_power在绝对梯度汇总成列向量后取p次幂并L1归一化，须显式提供有限p>0。

    random 无需前向/反向；magnitude 只读原权重；hessian 只运行前向。
    gradient/gradient_power/fisher/hybrid/hessian_fisher/hessian_gradient 同一次逐样本反向收集绝对梯度、梯度平方、输入二阶矩和幅值。
    collect_all=True 时任一方法均收集以上全部统计，便于各评分共享缓存。
    常驻统计仅为 CPU FP64 列向量，不保存完整逐权重 Fisher 或完整梯度矩阵。
    Fisher 是 E[g²]，不是 (E[|g|])²；每次反向对应一条序列的 mean next-token CE。

    返回 (scores, report)，report['layers'] 可由实验入口写成 layers/*.json。
    数据方法把模型移到 device；random/magnitude 保持原设备。恢复 requires_grad 和 train/eval 模式。
    """
    validate_score_parameters(method, hessian_alpha, score_power=score_power)
    if torch.is_inference_mode_enabled():
        raise RuntimeError("评分请在 inference_mode 外执行。")
    if (not isinstance(calibration_ids, torch.Tensor) or calibration_ids.ndim != 2
            or calibration_ids.shape[0] < 1 or calibration_ids.shape[1] < 2
            or calibration_ids.dtype != torch.long):
        raise ValueError("calibration_ids 应为 [nsamples, seqlen>=2] 的 long Tensor。")
    if (isinstance(gradient_row_chunk, bool) or not isinstance(gradient_row_chunk, Integral)
            or gradient_row_chunk < 1):
        raise ValueError("gradient_row_chunk 应为正整数。")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed 应为整数。")
    need_grad = bool(collect_all or method in ("gradient", "gradient_power", "fisher", "hybrid", "hessian_fisher", "hessian_gradient"))
    need_forward = need_grad or method == "hessian"
    need_magnitude = bool(collect_all or method != "random")
    if need_forward and getattr(model, "is_gradient_checkpointing", False):
        raise ValueError("评分前请关闭 gradient checkpointing，避免重复统计输入。")
    targets = _targets(model)
    if need_grad and any(layer.weight.grad is not None for _, layer in targets):
        raise ValueError("目标权重已有梯度，请先完成当前训练或清空梯度。")
    if need_grad and any(not hasattr(layer.weight, "register_post_accumulate_grad_hook") for _, layer in targets):
        raise RuntimeError("梯度统计需要 PyTorch 2.1 或以上版本。")
    if loss_scale is not None and (not math.isfinite(loss_scale) or loss_scale <= 0):
        raise ValueError("loss_scale 应为正有限数。")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("仅支持 CPU/CUDA。")
    if need_forward:
        model.to(device=device)
    if need_grad and loss_scale is None:
        loss_scale = 128.0 if any(layer.weight.dtype == torch.float16 for _, layer in targets) else 1.0
    parameters = list(model.parameters())
    gradient_flags = [parameter.requires_grad for parameter in parameters]
    modes = [(module, module.training) for module in model.modules()]
    states = {name: {"input_square_sum": torch.zeros(layer.in_features, dtype=torch.float64),
                     "column_abs_grad_sum": torch.zeros(layer.in_features, dtype=torch.float64),
                     "column_squared_grad_sum": torch.zeros(layer.in_features, dtype=torch.float64),
                     "input_tokens": 0, "input_calls": 0, "gradient_calls": 0}
              for name, layer in targets}
    handles, losses = [], []
    started = time.perf_counter()

    def input_observer(name):
        @torch.no_grad()
        def hook(layer, args):
            values = args[0].detach().reshape(-1, layer.in_features).float()
            if not torch.isfinite(values).all().item():
                raise FloatingPointError(f"{name}: 输入含 NaN/Inf。")
            state = states[name]
            state["input_square_sum"] += values.double().square().sum(dim=0).cpu()
            state["input_tokens"] += values.shape[0]
            state["input_calls"] += 1
        return hook

    def gradient_observer(name):
        @torch.no_grad()
        def hook(parameter):
            gradient = parameter.grad
            if gradient is None:
                raise RuntimeError(f"{name}: 未得到权重梯度。")
            absolute = torch.zeros(parameter.shape[1], device=gradient.device, dtype=torch.float64)
            squared = torch.zeros_like(absolute)
            try:
                for start in range(0, gradient.shape[0], int(gradient_row_chunk)):
                    chunk = gradient[start:start+gradient_row_chunk].detach().double()
                    if not torch.isfinite(chunk).all().item():
                        raise FloatingPointError(f"{name}: 梯度含 NaN/Inf。")
                    absolute += chunk.abs().sum(dim=0)
                    squared += chunk.square().sum(dim=0)
                states[name]["column_abs_grad_sum"] += (absolute/(gradient.shape[0]*loss_scale)).cpu()
                states[name]["column_squared_grad_sum"] += (squared/(gradient.shape[0]*loss_scale**2)).cpu()
                states[name]["gradient_calls"] += 1
            finally:
                parameter.grad = None
        return hook

    layers = {name: {"weight_name": name+".weight", "shape": list(layer.weight.shape)} for name, layer in targets}
    if need_magnitude:
        with torch.no_grad():
            for name, layer in targets:
                magnitude = torch.zeros(layer.in_features, dtype=torch.float64)
                for start in range(0, layer.out_features, int(gradient_row_chunk)):
                    chunk = layer.weight[start:start+gradient_row_chunk].detach().double()
                    if not torch.isfinite(chunk).all().item():
                        raise FloatingPointError(f"{name}: 权重含 NaN/Inf。")
                    magnitude += chunk.abs().sum(dim=0).cpu()
                layers[name]["mean_abs_weight_per_column"] = (magnitude/layer.out_features).tolist()
    try:
        if need_forward:
            model.eval()
            model.requires_grad_(False)
            for name, layer in targets:
                handles.append(layer.register_forward_pre_hook(input_observer(name)))
                if need_grad:
                    layer.weight.requires_grad_(True)
                    handles.append(layer.weight.register_post_accumulate_grad_hook(gradient_observer(name)))
            input_device = model.get_input_embeddings().weight.device
            for index, row in enumerate(calibration_ids):
                ids = row[None].to(input_device)
                with torch.set_grad_enabled(need_grad):
                    outputs = model(input_ids=ids, use_cache=False, return_dict=True,
                                    output_hidden_states=False, output_attentions=False)
                    if need_grad:
                        loss = F.cross_entropy(outputs.logits[:, :-1].float().reshape(-1, outputs.logits.shape[-1]),
                                               ids[:, 1:].reshape(-1), reduction="mean")
                        if not torch.isfinite(loss).item():
                            raise FloatingPointError("评分 CE 含 NaN/Inf。")
                        losses.append(loss.item())
                        (loss*loss_scale).backward()
                        del loss
                for name, _ in targets:
                    state = states[name]
                    if state["input_calls"] != index+1 or (need_grad and state["gradient_calls"] != index+1):
                        raise RuntimeError(f"{name}: 每个样本应调用目标 Linear 一次并产生一次所需梯度。")
                if show_progress:
                    suffix = f"CE={losses[-1]:.6f}" if need_grad else "仅前向统计"
                    print(f"评分 [{index+1}/{len(calibration_ids)}] {suffix}", flush=True)
                del ids, outputs
    finally:
        for handle in handles:
            handle.remove()
        if need_grad:
            for _, layer in targets:
                layer.weight.grad = None
        for parameter, flag in zip(parameters, gradient_flags):
            parameter.requires_grad_(flag)
        for module, training in modes:
            module.training = training
    for name, _ in targets:
        state = states[name]
        item = layers[name]
        if need_forward:
            item["input_hessian_diag"] = (state["input_square_sum"]/state["input_tokens"]).tolist()
        if need_grad:
            item["mean_abs_gradient_per_column"] = (state["column_abs_grad_sum"]/len(calibration_ids)).tolist()
            item["mean_squared_gradient_per_column"] = (state["column_squared_grad_sum"]/len(calibration_ids)).tolist()
        item.update({"num_gradient_samples": len(calibration_ids) if need_grad else 0,
                     "num_input_tokens": state["input_tokens"],
                     "available_statistics": [field for field in STATISTIC_FIELDS if field in item]})
    scores, reports = _score_reports(model, layers, method=method, seed=seed,
                                    hessian_alpha=hessian_alpha, score_power=score_power)
    info = reports_info(reports, method, seed, source=(
        "input_hdiag_times_mean_absolute_ce_gradient" if method == "hybrid" else "column_score_"+method),
        hessian_alpha=hessian_alpha, score_power=score_power)
    info.update({
        "loss": "per_sequence_mean_next_token_cross_entropy" if need_grad else None,
        "gradient_reduction": "absolute/square before sample averaging" if need_grad else None,
        "loss_scale": loss_scale if need_grad else None,
        "num_sequences": len(calibration_ids), "calibration_seqlen": calibration_ids.shape[1],
        "num_gradient_samples": len(calibration_ids) if need_grad else 0,
        "num_forward_samples": len(calibration_ids) if need_forward else 0,
        "mean_calibration_ce": sum(losses)/len(losses) if losses else None,
        "available_statistics": reports[targets[0][0]]["available_statistics"],
        "collect_all_statistics": bool(collect_all), "scoring_seconds": time.perf_counter()-started,
    })
    return scores, info
