"""双通路逐块校准：量化输入拟合原始浮点目标。"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ours.model_quant import (
    finalize_codebook_layers_,
    get_clipping_parameters,
    iter_codebook_linears,
    prepare_block_for_calibration,
    project_clipping_parameters_,
)
from ours.column_mixed_model import split_model_column_scores
from ours.column_gptq import validate_error_compensation, finalize_block_with_gptq_


class _InputCaptured(Exception):
    pass


def _map_tensors(value, function):
    if isinstance(value, torch.Tensor):
        return function(value)

    if isinstance(value, tuple):
        return tuple(
            _map_tensors(item, function)
            for item in value
        )

    if isinstance(value, list):
        return [
            _map_tensors(item, function)
            for item in value
        ]

    if isinstance(value, dict):
        return {
            key: _map_tensors(item, function)
            for key, item in value.items()
        }

    if value is None or isinstance(
        value, (bool, int, float, str)
    ):
        return value

    raise TypeError(
        "不支持的前向参数类型："
        f"{type(value).__name__}"
    )


def _cpu_cache(value):
    """创建独立的 CPU 缓存，并断开计算图。"""
    return _map_tensors(
        value,
        lambda tensor: tensor.detach().to(
            device="cpu",
            copy=True,
        ),
    )


def _hidden_input(batch):
    hidden = (
        batch["args"][0]
        if batch["args"]
        else batch["kwargs"].get("hidden_states")
    )

    if (
        not isinstance(hidden, torch.Tensor)
        or hidden.ndim != 3
    ):
        raise ValueError(
            "隐藏状态必须是 "
            "[batch, seqlen, hidden] Tensor。"
        )

    return hidden


def _hidden_output(output):
    if isinstance(output, (tuple, list)):
        if not output:
            raise ValueError(
                "block 返回了空 tuple/list。"
            )
        output = output[0]

    if (
        not isinstance(output, torch.Tensor)
        or not output.is_floating_point()
    ):
        raise TypeError(
            "block 必须返回浮点隐藏状态。"
        )

    return output


def _run_block(block, batch, device):
    # 使用独立输入副本，保持 CPU 缓存不变。
    moved = _map_tensors(
        batch,
        lambda tensor: tensor.to(
            device=device,
            copy=True,
        ),
    )

    output = block(
        *moved["args"],
        **moved["kwargs"],
    )

    return _hidden_output(output)


def _next_block_inputs(batches, outputs):
    """用输出替换隐藏状态，保留 mask、位置编码等参数。"""
    if len(batches) != len(outputs):
        raise ValueError(
            "输入批次数与输出批次数不一致。"
        )

    result = []

    for batch, output in zip(batches, outputs):
        args = batch["args"]
        kwargs = dict(batch["kwargs"])

        if args:
            args = (output,) + args[1:]
        else:
            kwargs["hidden_states"] = output

        result.append({
            "args": args,
            "kwargs": kwargs,
        })

    return result


def _decoder_blocks(model):
    for path in (
        "model.layers",
        "model.decoder.layers",
    ):
        try:
            blocks = model.get_submodule(path)
        except AttributeError:
            continue

        if (
            isinstance(blocks, nn.ModuleList)
            and len(blocks) > 0
        ):
            return path, blocks

    raise ValueError(
        "当前支持 Llama、Qwen2 和 OPT "
        "的 decoder 结构。"
    )


@torch.no_grad()
def capture_first_block_inputs(
    model,
    calibration_ids,
    *,
    batch_size=1,
):
    """
    采集第一个 block 的原始输入。

    calibration_ids:
        [样本数, seqlen]，要求 token 窗口无 padding。
    """
    if (
        not isinstance(calibration_ids, torch.Tensor)
        or calibration_ids.ndim != 2
        or calibration_ids.numel() == 0
        or calibration_ids.dtype not in (
            torch.int32,
            torch.int64,
        )
    ):
        raise ValueError(
            "calibration_ids 必须是"
            "非空二维整数 Tensor。"
        )

    if (
        not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError(
            "batch_size 必须为正整数。"
        )

    _, blocks = _decoder_blocks(model)

    input_device = (
        model.get_input_embeddings().weight.device
    )

    cached = []
    model.eval()

    def hook(module, args, kwargs):
        kwargs = dict(kwargs)

        for key in (
            "past_key_value",
            "past_key_values",
        ):
            if kwargs.get(key) is not None:
                raise ValueError(
                    "校准不接受已有 KV cache。"
                )

        if "use_cache" in kwargs:
            kwargs["use_cache"] = False

        batch = _cpu_cache({
            "args": args,
            "kwargs": kwargs,
        })

        _hidden_input(batch)
        cached.append(batch)

        raise _InputCaptured()

    handle = blocks[0].register_forward_pre_hook(
        hook,
        with_kwargs=True,
    )

    try:
        for start in range(
            0,
            calibration_ids.shape[0],
            batch_size,
        ):
            ids = calibration_ids[
                start:start + batch_size
            ].to(
                device=input_device,
                dtype=torch.long,
            )

            try:
                model(
                    input_ids=ids,
                    use_cache=False,
                )
            except _InputCaptured:
                pass
            else:
                raise RuntimeError(
                    "未捕获到第一个 block 的输入。"
                )
    finally:
        handle.remove()

    return cached


@torch.no_grad()
def _collect_outputs(block, batches, device):
    """执行固定参数下的前向，将输出缓存到 CPU。"""
    return [
        _cpu_cache(
            _run_block(block, batch, device)
        )
        for batch in batches
    ]


def _reference_power(references):
    """计算整个校准集的浮点目标平均能量。"""
    count = sum(
        tensor.numel()
        for tensor in references
    )

    energy = sum(
        tensor.double().square().sum().item()
        for tensor in references
    )

    if count == 0 or not math.isfinite(energy):
        raise FloatingPointError(
            "浮点参考输出为空或包含 NaN/Inf。"
        )

    return max(
        energy / count,
        1e-12,
    )


def _loss(output, reference, reference_power):
    """学生输出拟合原始浮点目标，保留梯度。"""
    if output.shape != reference.shape:
        raise ValueError(
            "学生输出与浮点参考输出形状不一致。"
        )

    return F.mse_loss(
        output.float(),
        reference.float(),
    ) / reference_power


@torch.no_grad()
def _score(
    block,
    quant_batches,
    references,
    device,
    reference_power,
):
    """使用量化前缀输入，统计完整校准集上的误差。"""
    error = 0.0
    count = 0

    for batch, reference in zip(
        quant_batches,
        references,
    ):
        output = _run_block(
            block,
            batch,
            device,
        )

        reference = reference.to(
            device=device
        )

        if output.shape != reference.shape:
            raise ValueError(
                "学生输出与浮点参考输出形状不一致。"
            )

        error += (
            output.float() - reference.float()
        ).square().sum(
            dtype=torch.float64
        ).item()

        count += reference.numel()

    mse = error / count

    if not math.isfinite(mse):
        raise FloatingPointError(
            "校准误差包含 NaN/Inf。"
        )

    return {
        "mse": mse,
        "nmse": mse / reference_power,
    }


@torch.no_grad()
def _cached_score(
    outputs,
    references,
    reference_power,
):
    """利用已缓存的输出统计固化后的误差。"""
    error = 0.0
    count = 0

    for output, reference in zip(
        outputs,
        references,
    ):
        if output.shape != reference.shape:
            raise ValueError(
                "固化后的输出与浮点参考输出形状不一致。"
            )

        error += (
            output.float() - reference.float()
        ).square().sum(
            dtype=torch.float64
        ).item()

        count += reference.numel()

    mse = error / count

    if not math.isfinite(mse):
        raise FloatingPointError(
            "固化后的输出包含 NaN/Inf。"
        )

    return {
        "mse": mse,
        "nmse": mse / reference_power,
    }


@torch.no_grad()
def _snapshot_ratios(block):
    return {
        name: (
            layer.clipping.clip_ratio
            .detach()
            .cpu()
            .clone()
        )
        for name, layer in iter_codebook_linears(
            block
        )
    }


@torch.no_grad()
def _restore_ratios(block, state):
    for name, layer in iter_codebook_linears(
        block
    ):
        layer.clipping.clip_ratio.copy_(
            state[name]
        )

    project_clipping_parameters_(block)


@torch.no_grad()
def _ratio_statistics(block):
    result = {}

    for name, layer in iter_codebook_linears(
        block
    ):
        ratio = (
            layer.clipping.clip_ratio
            .detach()
            .cpu()
        )

        result[name] = {
            "min": ratio.min().item(),
            "mean": ratio.mean().item(),
            "max": ratio.max().item(),
            "fraction_below_one": (
                (ratio < 1).float().mean().item()
            ),
        }

    return result


@torch.enable_grad()
def calibrate_block(
    block,
    quant_batches,
    *,
    float_batches,
    device="cuda:0",
    epochs=5,
    learning_rate=1e-3,
    max_grad_norm=1.0,
    seed=0,
    start_index=0,
    quantization_kwargs=None,
    show_progress=True,
    inference_format="dense",
    inference_kwargs=None,
    error_compensation="none",
    gptq_kwargs=None,
):
    """
    float_batches:
        原始浮点前缀产生的输入，用于生成固定目标。

    quant_batches:
        已量化前缀产生的输入，用于训练当前 block。

    返回：
        next_float_batches
        next_quant_batches
        report

    返回前，当前 block 会被固化并移回 CPU。
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "请在 inference_mode 外进行校准。"
        )

    if inference_format not in ("dense", "packed"):
        raise ValueError("inference_format 应为 dense 或 packed。")
    gptq_options = validate_error_compensation(error_compensation, gptq_kwargs)

    if (
        not float_batches
        or len(float_batches) != len(quant_batches)
    ):
        raise ValueError(
            "两条通路必须包含相同数量的非空批次。"
        )

    for fp_batch, q_batch in zip(
        float_batches,
        quant_batches,
    ):
        if (
            _hidden_input(fp_batch).shape
            != _hidden_input(q_batch).shape
        ):
            raise ValueError(
                "两条通路对应批次的输入形状不一致。"
            )

    if (
        not isinstance(epochs, int)
        or epochs < 0
    ):
        raise ValueError(
            "epochs 必须是非负整数。"
        )

    if (
        not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "learning_rate 必须是有限正数。"
        )

    if (
        not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError(
            "max_grad_norm 必须是有限正数。"
        )

    if any(
        True
        for _ in iter_codebook_linears(block)
    ):
        raise ValueError(
            "当前 block 必须尚未进行量化替换。"
        )

    options = dict(
        quantization_kwargs or {}
    )

    reserved = {
        "seed",
        "start_index",
        "init_device",
        "show_progress",
    }

    if reserved.intersection(options):
        raise ValueError(
            "seed/start_index/init_device/"
            "show_progress 由校准接口管理。"
        )
    if error_compensation == "gptq":
        if options.get("column_scores") is None:
            raise ValueError("码本GPTQ需要列位宽分配；统一位宽可提供单一区段的列分数。")
        if (options.get("codebook_weighting", "none") != "none"
                or options.get("codebook_init_weighting") not in (None, "none")):
            raise ValueError("本版本码本GPTQ要求初始化和更新均不加权；分数仅用于分配列位宽。")

    device = torch.device(device)
    started = time.perf_counter()

    block.to(device=device)
    block.eval()

    try:
        # 1. 当前 block 仍为原始浮点结构。
        # 目标只从干净的浮点输入生成。
        references = _collect_outputs(
            block,
            float_batches,
            device,
        )

        power = _reference_power(
            references
        )

        next_float_batches = _next_block_inputs(
            float_batches,
            references,
        )

        # 2. 使用原始权重初始化码本，安装校准层。
        initialization = (
            prepare_block_for_calibration(
                block,
                seed=seed,
                start_index=start_index,
                init_device=device,
                show_progress=show_progress,
                **options,
            )
        )

        parameters = get_clipping_parameters(
            block
        )

        if not parameters:
            raise RuntimeError(
                "未找到可学习的裁剪参数。"
            )

        optimizer = torch.optim.Adam(
            parameters,
            lr=learning_rate,
        )

        use_scaler = (
            device.type == "cuda"
            and any(
                layer.weight.dtype == torch.float16
                for _, layer in iter_codebook_linears(
                    block
                )
            )
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_scaler,
        )

        # 3. 初始候选也使用量化前缀输入。
        initial = _score(
            block,
            quant_batches,
            references,
            device,
            power,
        )

        best = dict(initial)
        best_epoch = 0
        best_state = _snapshot_ratios(
            block
        )

        history = [{
            "epoch": 0,
            **initial,
        }]

        skipped_steps = 0

        generator = torch.Generator(
            device="cpu"
        ).manual_seed(
            seed + start_index
        )

        for epoch in range(1, epochs + 1):
            order = torch.randperm(
                len(quant_batches),
                generator=generator,
            ).tolist()

            for index in order:
                optimizer.zero_grad(
                    set_to_none=True
                )

                # 学生输入来自量化前缀。
                output = _run_block(
                    block,
                    quant_batches[index],
                    device,
                )

                # 目标保持为原始浮点通路的输出。
                reference = references[index].to(
                    device=device
                )

                loss = _loss(
                    output,
                    reference,
                    power,
                )

                if not torch.isfinite(loss).item():
                    raise FloatingPointError(
                        "训练 loss 包含 NaN/Inf。"
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    max_norm=max_grad_norm,
                    error_if_nonfinite=not use_scaler,
                )

                previous_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                if (
                    scaler.get_scale()
                    < previous_scale
                ):
                    skipped_steps += 1

                project_clipping_parameters_(
                    block
                )

                del output, reference, loss

            score = _score(
                block,
                quant_batches,
                references,
                device,
                power,
            )

            history.append({
                "epoch": epoch,
                **score,
            })

            if score["nmse"] < best["nmse"]:
                best = dict(score)
                best_epoch = epoch
                best_state = _snapshot_ratios(
                    block
                )

            if show_progress:
                print(
                    f"  epoch {epoch}/{epochs}: "
                    f"NMSE={score['nmse']:.6e}, "
                    f"best={best['nmse']:.6e}",
                    flush=True,
                )

        # 4. 恢复最佳参数并固化当前 block。
        optimizer.zero_grad(
            set_to_none=True
        )

        _restore_ratios(
            block,
            best_state,
        )

        ratios = _ratio_statistics(
            block
        )

        if error_compensation == "gptq":
            count, compensation = finalize_block_with_gptq_(
                block, quant_batches, run_block=_run_block, device=device,
                inference_format=inference_format, inference_kwargs=inference_kwargs,
                show_progress=show_progress, **gptq_options)
        else:
            count = finalize_codebook_layers_(
                block, inference_format=inference_format, inference_kwargs=inference_kwargs)
            compensation = {"method": "none"}

        # 5. 使用固化后的 block 重新前向。
        # 这些实际量化输出将作为下一 block 的学生输入。
        quant_outputs = _collect_outputs(
            block,
            quant_batches,
            device,
        )

        final_score = _cached_score(
            quant_outputs,
            references,
            power,
        )

        next_quant_batches = _next_block_inputs(
            quant_batches,
            quant_outputs,
        )

        report = {
            "inference_format": inference_format,
            "error_compensation": compensation,
            "input_source": "quantized_prefix",
            "target_source": "original_float_prefix",
            "quantized_linear_layers": count,
            "calibration_batches": len(quant_batches),
            "calibration_samples": sum(
                _hidden_input(batch).shape[0]
                for batch in quant_batches
            ),
            "epochs": epochs,
            "learning_rate": learning_rate,
            "initial": initial,
            "best": best,
            "finalized": final_score,
            "best_epoch": best_epoch,
            "amp_skipped_steps": skipped_steps,
            "history": history,
            "clip_ratio_statistics": ratios,
            "initialization": initialization,
            "calibration_seconds": (
                time.perf_counter() - started
            ),
        }

        return (
            next_float_batches,
            next_quant_batches,
            report,
        )

    finally:
        block.to(device="cpu")


def calibrate_model(
    model,
    calibration_ids,
    *,
    device="cuda:0",
    batch_size=1,
    epochs=5,
    learning_rate=1e-3,
    max_grad_norm=1.0,
    seed=0,
    quantization_kwargs=None,
    show_progress=True,
    column_scores=None,
    inference_format="dense",
    inference_kwargs=None,
    error_compensation="none",
    gptq_kwargs=None,
):
    """
    保持原实验入口的调用接口：

        model, report = calibrate_model(...)

    返回模型已完成固化，位于 CPU。

    column_scores:
        可选，{完整 Linear 层名: 原始列顺序的分数 Tensor}。
        例如 model.layers.0.self_attn.q_proj，不含 .weight。
        提供后启用整列混合精度，要求覆盖全部 decoder blocks 的 Linear。
        单个 block 的分数只能用于 calibrate_block，不能代替全模型统计。
        quantization_kwargs 内仍传 group_size/init_method 等普通配置，
        并可加入 bit_ratios/target_avg_bits。原统一位宽调用保持兼容。

    inference_format:
        dense 保持原实验路径；packed 在每个 block 校准后导出压缩索引推理层。
        后续 block 的学生输入由所选推理表示实际前向产生。

    error_compensation:
        gptq在每个block裁剪完成后，固定码本和尺度并逐列反馈，再产生下一block学生输入。
        分数仅划分列位宽，码本两步均不加权；none保持原量化过程。
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "请在 inference_mode 外进行校准。"
        )

    if inference_format not in ("dense", "packed"):
        raise ValueError("inference_format 应为 dense 或 packed。")
    if inference_format == "dense" and inference_kwargs:
        raise ValueError("inference_kwargs 只用于 packed 模式。")
    gptq_options = validate_error_compensation(error_compensation, gptq_kwargs)

    device = torch.device(device)

    if device.type not in ("cpu", "cuda"):
        raise ValueError(
            "当前支持 CPU/CUDA。"
        )

    if device.type == "cuda":
        torch.cuda.get_device_properties(
            device
        )
        torch.cuda.set_device(device)

    if any(
        True
        for _ in iter_codebook_linears(model)
    ):
        raise ValueError(
            "请从原始浮点模型开始。"
        )

    path, blocks = _decoder_blocks(
        model
    )

    # 列重要性提前在原始浮点模型上收集；整个校准期间保持不变。
    options = dict(quantization_kwargs or {})
    if error_compensation == "gptq":
        if column_scores is None:
            raise ValueError("码本GPTQ需要提供全模型column_scores以确定各列位宽。")
        if (options.get("codebook_weighting", "none") != "none"
                or options.get("codebook_init_weighting") not in (None, "none")):
            raise ValueError("本版本码本GPTQ要求初始化和更新均不加权；分数仅用于分配列位宽。")
    if "column_scores" in options:
        raise ValueError("全模型 column_scores 请作为独立参数传入。")
    if column_scores is None:
        if options.get("bit_ratios") is not None or options.get("target_avg_bits") is not None:
            raise ValueError("混合精度配置需要提供全模型 column_scores。")
        block_scores = None
    else:
        block_scores = split_model_column_scores(model, column_scores, block_path=path)

        # 在第一个 block 被修改前检查所有层的配额与分组是否可行。
        from ours.column_allocation import allocate_column_bits
        for index, block in enumerate(blocks):
            for relative_name, scores in block_scores[index].items():
                linear = block.get_submodule(relative_name)
                allocate_column_bits(
                    scores, bit_ratios=options.get("bit_ratios"),
                    out_features=linear.out_features,
                    column_alignment=options.get("group_size", 128),
                    target_avg_bits=options.get("target_avg_bits"),
                )

    model.to(device="cpu")
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = False

    started = time.perf_counter()

    first_inputs = capture_first_block_inputs(
        model,
        calibration_ids,
        batch_size=batch_size,
    )

    # 第一个 block 前没有量化误差，两条通路输入相同。
    # 后续分别创建新缓存，不原地修改已有缓存。
    float_batches = first_inputs
    quant_batches = first_inputs

    del first_inputs

    reports = []
    start_index = 0

    for index, block in enumerate(blocks):
        name = f"{path}.{index}"
        block_options = dict(options)
        if block_scores is not None:
            block_options["column_scores"] = block_scores[index]

        if show_progress:
            print(
                f"\n[{index + 1}/{len(blocks)}] {name}",
                flush=True,
            )

        (
            float_batches,
            quant_batches,
            report,
        ) = calibrate_block(
            block,
            quant_batches,
            float_batches=float_batches,
            device=device,
            epochs=epochs,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            seed=seed,
            start_index=start_index,
            quantization_kwargs=block_options,
            show_progress=show_progress,
            inference_format=inference_format,
            inference_kwargs=inference_kwargs,
            error_compensation=error_compensation,
            gptq_kwargs=gptq_options if error_compensation == "gptq" else None,
        )

        report["name"] = name
        reports.append(report)

        start_index += report[
            "quantized_linear_layers"
        ]

    model.eval()

    return model, {
        "inference_format": inference_format,
        "error_compensation": error_compensation,
        "gptq_parameters": gptq_options if error_compensation == "gptq" else None,
        "method": (
            "column_mixed_codebook_learnable_clipping"
            if block_scores is not None
            else "codebook_learnable_clipping"
        ),
        "input_shape": list(calibration_ids.shape),
        "batch_size": batch_size,
        "seed": seed,
        "quantization": options,
        "column_score_source": (
            "precomputed_original_float_model"
            if block_scores is not None else None
        ),
        "reference_propagation": (
            "floating_point_outputs"
        ),
        "student_propagation": (
            "quantized_outputs"
        ),
        "loss": (
            "quantized_block_on_quantized_input"
            "_vs_original_float_target"
        ),
        "quantized_linear_layers": start_index,
        "calibration_seconds": (
            time.perf_counter() - started
        ),
        "blocks": reports,
    }
