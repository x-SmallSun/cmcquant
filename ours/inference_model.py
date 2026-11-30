"""校准层到压缩推理层的适配，以及显式的模型状态导出/恢复接口。

模型状态恢复到调用方按原 config 构造的模型中；不依赖 HF 自定义架构注册。
文件保存由实验入口决定，本模块不自动写磁盘，也不执行 PPL。
"""

import torch

from ours.inference_linear import CodebookInferenceLinear


MODEL_FORMAT = "cmcquant.codebook_model.v1"


def _replace(root, name, layer):
    if not name:
        raise ValueError("请传入包含目标层的模型；单层使用 export_payload/from_payload。")
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, child, layer)


@torch.no_grad()
def pack_calibration_layer(layer, *, row_chunk_size=128, accumulation_dtype=None):
    """读取校准层的最终索引与尺度，不重新拟合码本或重新分配列位宽。"""
    from ours.column_mixed_linear import ColumnMixedPrecisionLinear
    from ours.quant_linear import CodebookLinear

    if isinstance(layer, ColumnMixedPrecisionLinear):
        fake_weight, codes = layer.export_quantized_weight(return_codes=True, column_order="reordered")
        del fake_weight
        scales = layer.clipping.effective_scales().detach()
        sections = []
        for bit, start, stop in layer._sections:
            sections.append({"n_bits": bit, "codes": codes[:, start:stop],
                "group_size": layer.group_size,
                "codebook_rows": layer.codebook_rows,
                "codebook": getattr(layer.clipping, f"codebook_{bit}"),
                "scales": scales[:, start//layer.group_size:stop//layer.group_size]})
        permutation = layer.permutation
    elif isinstance(layer, CodebookLinear):
        fake_weight, codes = layer.clipping(layer.weight, return_codes=True)
        del fake_weight
        centers = layer.clipping.codebook
        # 一般是 2**bit 个中心；也接受非 2 的幂中心数和退化单中心码本。
        bit = max(1, (centers.numel()-1).bit_length())
        sections = [{"n_bits": bit, "codes": codes.reshape(layer.out_features, layer.in_features),
                     "group_size": layer.group_size, "codebook": centers,
                     "scales": layer.clipping.get_thresholds().detach()}]
        permutation = None
    else:
        raise TypeError("只接受 CodebookLinear 或 ColumnMixedPrecisionLinear 校准层。")
    result = CodebookInferenceLinear.from_codes(
        sections, permutation=permutation, bias=layer.bias, weight_dtype=layer.weight.dtype,
        row_chunk_size=row_chunk_size, accumulation_dtype=accumulation_dtype)
    result.train(layer.training)
    return result


def iter_packed_linears(model):
    for name, layer in model.named_modules():
        if isinstance(layer, CodebookInferenceLinear):
            yield name, layer


def packed_model_storage(model):
    """统计常驻 Tensor 字节；不含序列化文件头、激活和临时解码工作区。"""
    layers = {name: layer.storage_report() for name, layer in iter_packed_linears(model)}
    all_tensors = list(model.parameters())+list(model.buffers())
    unique = {id(tensor): tensor for tensor in all_tensors}
    return {"packed_linear_layers": len(layers), "layers": layers,
            "packed_linear_tensor_bytes": sum(layer["tensor_bytes"] for layer in layers.values()),
            "model_tensor_bytes": sum(tensor.numel()*tensor.element_size() for tensor in unique.values()),
            "file_headers_included": False, "temporary_decoded_weights_included": False}


@torch.no_grad()
def export_packed_model_state(model, *, cpu=True):
    """返回压缩层布局和完整模型状态的独立快照；调用方显式保存才会写盘。

    包含 embeddings/norm/lm_head 等未量化参数，可恢复完整前向。
    model.config/tokenizer 由实验入口另外保存，不以该格式冒充 HF 原生检查点。
    """
    from ours.column_mixed_linear import ColumnMixedPrecisionLinear
    from ours.quant_linear import CodebookLinear

    if any(isinstance(layer, (CodebookLinear, ColumnMixedPrecisionLinear)) for layer in model.modules()):
        raise ValueError("请先完成全部校准层的固化，再导出推理模型。")
    layouts = {name: layer.metadata() for name, layer in iter_packed_linears(model)}
    if not layouts or "" in layouts:
        raise ValueError("请传入包含压缩推理层的模型；单层使用 export_payload。")
    return {"format": MODEL_FORMAT, "layers": layouts, "state_dict": {
        name: tensor.detach().to(device="cpu" if cpu else tensor.device, copy=True)
        for name, tensor in model.state_dict().items()}}


@torch.no_grad()
def load_packed_model_state_(model, payload):
    """原地安装压缩 Linear，再严格加载完整状态；返回原 model。

    model 应由同一原始 config 构造，非 meta，且不使用 device_map/offload。
    不加载原始浮点检查点也可以：随机初始化同架构模型后调用本接口。
    """
    if payload["format"] != MODEL_FORMAT:
        raise ValueError("不支持的压缩模型格式版本。")
    if any(tensor.device.type == "meta" for tensor in list(model.parameters())+list(model.buffers())):
        raise ValueError("请用非 meta 模型恢复状态；本接口暂不处理 meta/offload。")
    state, layouts = payload["state_dict"], payload["layers"]
    if not layouts:
        raise ValueError("压缩模型布局不能为空。")
    replacements = []
    for name, metadata in layouts.items():
        target = model.get_submodule(name)
        if (getattr(target, "in_features", None) != metadata["in_features"]
                or getattr(target, "out_features", None) != metadata["out_features"]):
            raise ValueError(f"{name}: 目标模型的 Linear 形状与保存布局不同。")
        prefix = name+"."
        local_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        replacement = CodebookInferenceLinear.from_payload({"metadata": metadata, "state_dict": local_state})
        reference = next(target.parameters(), None)
        if reference is None:
            reference = next(target.buffers(), None)
        if reference is not None:
            replacement.to(device=reference.device)
        replacements.append((name, replacement))
    for name, replacement in replacements:
        _replace(model, name, replacement)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.eval()
    return model
