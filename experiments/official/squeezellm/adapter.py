"""squeezellm: author quantization core with recorded model compatibility."""
import ast
import copy
import gc
import hashlib
import importlib
import importlib.abc
import importlib.util
import logging
import sys
import time
import types
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.official._source import OfficialCode, capture_inputs, _first, finalize_evaluation_dtype


@torch.enable_grad()
def _official_fisher(model, ids, grad_code, device):
    source = grad_code.load('run')
    targets = [(f'model.layers.{i}.{name}', linear)
               for i, block in enumerate(model.model.layers)
               for name, linear in block.named_modules() if isinstance(linear, nn.Linear)]
    expected = [linear for block in model.model.layers for linear in source.get_modules(block)]
    assert {id(layer) for _, layer in targets} == {id(layer) for layer in expected}
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    model.to(device).eval().requires_grad_(False)
    handles = []
    losses = []
    accumulated = {}
    counts = {name: 0 for name, _ in targets}
    started = time.perf_counter()
    def offload(name):
        @torch.no_grad()
        def collect(parameter):
            # The author hook already squared the gradient in the parameter
            # dtype. Accumulate in that SAME dtype, in sequence order, on CPU.
            # Avoid keeping another full 7B/8B model of gradients on the GPU.
            squared = parameter.grad.detach().cpu()
            if not torch.isfinite(squared).all():
                raise FloatingPointError(f'Non-finite squared gradient: {name}')
            if name not in accumulated:
                accumulated[name] = squared.clone()
            else:
                accumulated[name].add_(squared)
            counts[name] += 1
            parameter.grad = None
        return collect
    try:
        for name, linear in targets:
            linear.weight.grad = None
            linear.weight.requires_grad_(True)
            handles.append(linear.weight.register_hook(source.square_grad_hook))
            handles.append(linear.weight.register_post_accumulate_grad_hook(offload(name)))
        for index, row in enumerate(ids):
            sample = row[None].to(device)
            output = model(input_ids=sample, labels=sample, use_cache=False)
            loss = output.loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite official Fisher CE')
            loss.backward()
            if any(count != index+1 for count in counts.values()):
                raise RuntimeError('A target weight did not contribute once per Fisher sequence')
            losses.append(loss.item())
            print(f'Official Fisher [{index+1}/{len(ids)}] CE={losses[-1]:.6f}', flush=True)
            del sample, output, loss
        fisher = {}
        for name, linear in targets:
            values = accumulated.pop(name)
            if values is None or not torch.isfinite(values).all():
                raise FloatingPointError(f'Invalid Fisher gradient: {name}')
            fisher[name] = values.float()
            linear.weight.grad = None
    finally:
        for handle in handles:
            handle.remove()
        for parameter, enabled in flags:
            parameter.requires_grad_(enabled)
            parameter.grad = None
        model.cpu()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
    return fisher, {"formula": "sum_sequence((d mean_next_token_CE / dW)^2)",
        "hook": "author run.py::train.square_grad_hook", "accumulation_dtype": str(targets[0][1].weight.dtype),
        "accumulation_device": "cpu", "accumulation_order": "same sequence order as author",
        "seconds": time.perf_counter()-started, "mean_ce": float(np.mean(losses)), "persisted": False}

def quantize_squeezellm(model, ids, args, root, device):
    if torch.device(device).type != 'cuda':
        raise ValueError('SqueezeLLM inference requires the official CUDA extension')
    from experiments.official.squeezellm.cuda_backend import load_backend
    _, cuda_manifest = load_backend()
    code, grad = OfficialCode(root, 'sq', device), OfficialCode(root, 'grad', device)
    kmeans = code.load('quantization.nuq')
    outliers = code.load('squeezellm.outliers')
    pack = code.load('squeezellm.quant')
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear) and name.startswith('model.layers.'):
            if layer.in_features % 128 or layer.out_features % 128:
                raise ValueError(f'{name}: official W4 CUDA requires dimensions divisible by 128')
    outlier_range = args.outlier_range
    range_selection = None
    if getattr(args, 'target_magnitude_percent', None) is not None:
        from experiments.official.squeezellm.select_range import select_outlier_range
        targets_for_range = [(name, layer) for name, layer in model.named_modules()
                             if isinstance(layer, nn.Linear) and name.startswith('model.layers.')]
        outlier_range, range_selection = select_outlier_range(targets_for_range, args.target_magnitude_percent)
        print(f'Author IQR RANGE={outlier_range:.10g}, magnitude percent={range_selection["actual_magnitude_percent"]:.6f}', flush=True)
    fisher, fisher_report = _official_fisher(model, ids, grad, device)
    targets = [(name, layer) for name, layer in model.named_modules()
               if isinstance(layer, nn.Linear) and name.startswith('model.layers.')]
    # Same threshold formula as author generate_outlier_config.py. The range
    # is explicit; no project-specific search for a fixed total sparse budget.
    generator = code.repo / 'quantization/generate_outlier_config.py'
    code.sources[str(generator.relative_to(code.repo))] = hashlib.sha256(generator.read_bytes()).hexdigest()
    thresholds = {}
    for name, linear in targets:
        values = linear.weight.detach().float().cpu().numpy()
        q1, q3 = np.quantile(values, [0.25, 0.75])
        minimum = q1 - outlier_range * (q3 - q1)
        maximum = q3 + outlier_range * (q3 - q1)
        thresholds[name] = float(max(abs(minimum), abs(maximum)))
    plan = {"method": "author_IQR_formula_with_explicit_range",
            "outlier_range": outlier_range,
            "thresholds": thresholds,
            "sensitivity_percent": args.sensitivity_percent,
            "total_sparse_percent": "measured; not forced to 0.45",
            "storage_assumptions": {"sparse_value_dtype": "torch.float32 (author pack2)"}}
    reports = []
    from threadpoolctl import threadpool_limits
    with ThreadPoolExecutor(max_workers=args.kmeans_workers) as pool, threadpool_limits(limits=1):
        for index, (name, linear) in enumerate(targets):
            print(f'Official SqueezeLLM [{index+1}/{len(targets)}] {name}', flush=True)
            # Source removal works on dictionaries keyed by matrix name.
            dense = {name: linear.weight.detach().float().cpu()}
            gradients = {name: fisher[name]}
            sparse = outliers.remove_outliers(dense, args.sensitivity_percent,
                {name: thresholds[name]}, gradients)[0][0]
            values = dense[name].numpy()
            score = fisher.pop(name).numpy()
            def tasks():
                for row in range(linear.out_features):
                    sample_weight = score[row] * (values[row] != 0)
                    if sample_weight.sum() == 0:
                        sample_weight = np.ones_like(sample_weight)
                    yield values[row, :, None], sample_weight, 2**args.n_bit
            results = list(pool.map(kmeans.kmeans_fit, tasks()))
            lut = [[(centers, labels)] for centers, labels in results]
            packed = pack.QuantLinearLUT(args.n_bit, linear.in_features, linear.out_features,
                                        linear.bias is not None, include_sparse=True)
            with torch.no_grad():
                packed.pack2(linear, (lut, sparse.to_sparse()), include_sparse=True)
            packed.numvals = packed.vals.numel()
            buffer_bits = {key: value.numel()*value.element_size()*8 for key, value in packed.named_buffers()}
            reports.append({"name": name, "rows": linear.out_features, "columns": linear.in_features,
                "protected_weights": int((sparse != 0).sum()), "csr_nonzeros": packed.numvals,
                "storage_bits": buffer_bits, "packed": True, "sparse_layout": "csr"})
            parent, _, leaf = name.rpartition('.')
            setattr(model.get_submodule(parent), leaf, packed)
            del gradients, dense, sparse, score, results, lut
    total = sum(layer.in_features * layer.out_features for _, layer in targets)
    bits = sum(sum(report['storage_bits'].values()) for report in reports)
    return {"optimizations": ["official_CE_squared_gradient_Fisher", "official_per_row_weighted_KMeans",
            "official_sensitive_and_IQR_outlier_extraction", "official_pack2_low_bit_and_CSR_residual"],
        "variant": "dense_sparse", "outlier_range": outlier_range,
        "sensitivity_percent": args.sensitivity_percent, "sparsity_plan": plan, "range_selection": range_selection,
        "fisher": fisher_report, "linears": reports, "quantized_linear_layers": len(reports),
        "actual_sparse_percent": 100*sum(item['protected_weights'] for item in reports)/total,
        "actual_packed_bits_per_quantized_linear_weight": bits/total,
        "official_sources": [code.provenance(), grad.provenance()],
        "storage": "official_bitpacked_LUT_and_CSR_in_memory", "packed": True,
        "inference_backend": "official_squeezellm_cuda", "cuda_extension": cuda_manifest,
        "compatibility": ["NumPy2 byte-label conversion", "author Fisher hook on current HF model",
            "same-dtype squared-gradient CPU accumulation", "thread pool for author kmeans_fit",
            "author IQR formula evaluated in memory with explicit range", "author CUDA forward; isolated extension with recorded PyTorch API compatibility", "single-vector bias output buffer promoted to FP32 as required by author CUDA"],
        "model_persisted": False, "fisher_persisted": False}
