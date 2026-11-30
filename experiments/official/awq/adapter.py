"""awq: author quantization core with recorded model compatibility."""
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

@torch.no_grad()
def quantize_awq(model, ids, args, root, device):
    code = OfficialCode(root, 'awq', device)
    scale = code.load('quantize.auto_scale')
    clip = code.load('quantize.auto_clip')
    quantizer = code.load('quantize.quantizer')
    x, kwargs = capture_inputs(model, ids, device)
    qconfig = {"zero_point": True, "q_group_size": args.group_size}
    reports = []
    for index, block in enumerate(model.model.layers):
        print(f'Official AWQ [{index+1}/{len(model.model.layers)}]', flush=True)
        block.to(device)
        features = defaultdict(list)
        handles = []
        for name, layer in block.named_modules():
            if isinstance(layer, nn.Linear):
                def hook(module, inputs, output, name=name):
                    features[name].append(inputs[0].detach().cpu())
                handles.append(layer.register_forward_hook(hook))
        try:
            # As in official run_awq: propagate the clean block output before
            # applying AWQ transformations; do not introduce GPTQ feedback.
            following = torch.cat([_first(block(row[None].to(device), **kwargs)).cpu() for row in x])
        finally:
            for handle in handles:
                handle.remove()
        features = {name: torch.cat(values) for name, values in features.items()}
        scaling = scale.auto_scale_block(block, dict(kwargs), args.n_bit, qconfig, features)
        scale.apply_scale(block, scaling, input_feat_dict=features)
        clipping = clip.auto_clip_block(block, args.n_bit, qconfig, features)
        clip.apply_clip(block, clipping)
        for name, layer in block.named_modules():
            if isinstance(layer, nn.Linear):
                layer.weight.copy_(quantizer.pseudo_quantize_tensor(layer.weight, n_bit=args.n_bit, **qconfig))
        block.cpu()
        reports.append({"block": index, "scale_groups": len(scaling), "clipped_linears": [name for name, _ in clipping]})
        x = following
        del features, scaling, clipping
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
    return {"optimizations": ["official_activation_aware_scale_search", "official_clipping_search"],
            "group_size": args.group_size, "blocks": reports, "official_sources": [code.provenance()],
            "compatibility": ["isolated imports", "microbatched AWQ scale objective", "HF block kwargs"],
            "storage": "dequantized_float", "packed": False}
