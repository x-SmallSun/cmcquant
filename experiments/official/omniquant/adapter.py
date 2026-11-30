"""omniquant: author quantization core with recorded model compatibility."""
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

def _modern_omni_factory(code, model):
    linear_class = code.load('quantize.int_linear').QuantLinear
    norm_class = code.load('quantize.omni_norm').OmniLlamaRMSNorm
    def factory(config, original, args):
        block = copy.deepcopy(original)
        for key in ('input_layernorm', 'post_attention_layernorm'):
            original_norm = getattr(block, key)
            norm = norm_class(original_norm, eps=original_norm.variance_epsilon)
            norm._buffers['weight'] = norm.weight.detach().clone()
            setattr(block, key, norm)
        for name, linear in list(block.named_modules()):
            if isinstance(linear, nn.Linear):
                parent, _, leaf = name.rpartition('.')
                target = block.get_submodule(parent) if parent else block
                replacement = linear_class(linear, args.weight_quant_params, args.act_quant_params)
                # Author QuantLinear stores frozen weights as buffers. New
                # PyTorch otherwise treats a temporary alias of an unchanged
                # Parameter as a newly registered trainable Parameter.
                replacement._buffers['weight'] = replacement.weight.detach().clone()
                if replacement.bias is not None:
                    replacement._buffers['bias'] = replacement.bias.detach().clone()
                setattr(target, leaf, replacement)
        base_forward = type(block).forward
        def tuple_forward(this, hidden_states, attention_mask=None, position_ids=None, **kwargs):
            if position_ids is None:
                position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None]
            kwargs.setdefault('position_embeddings', model.model.rotary_emb(hidden_states, position_ids))
            kwargs.setdefault('cache_position', position_ids[0])
            output = base_forward(this, hidden_states, attention_mask=attention_mask,
                                  position_ids=position_ids, **kwargs)
            return output if isinstance(output, tuple) else (output,)
        block.forward = types.MethodType(tuple_forward, block)
        return block
    return factory, linear_class

def quantize_omniquant(model, ids, args, root, device):
    code = OfficialCode(root, 'omni', device)
    entry = code.load('quantize.omniquant')
    factory, linear_class = _modern_omni_factory(code, model)
    entry.QuantLlamaDecoderLayer = factory
    qargs = SimpleNamespace(net='llama', model=args.model, nsamples=len(ids), batch_size=1,
        deactive_amp=False, epochs=args.epochs, aug_loss=False, resume=None,
        let=False, lwc=True, abits=16, wbits=args.n_bit, alpha=0.5,
        group_size=None if args.group_size == -1 else args.group_size,
        let_lr=0.005, lwc_lr=args.lwc_lr, wd=0.0, real_quant=False, output_dir=args.output_dir)
    qargs.weight_quant_params = dict(n_bits=args.n_bit, per_channel_axes=[0], symmetric=False,
        dynamic_method='per_channel', group_size=qargs.group_size, lwc=True, disable_zero_point=False)
    qargs.act_quant_params = dict(n_bits=16, per_channel_axes=[], symmetric=False, dynamic_method='per_token')
    model.requires_grad_(False)
    model.model.rotary_emb.to(device)
    lm = SimpleNamespace(model=model, device=torch.device(device), _device=torch.device(device), seqlen=ids.shape[1])
    logger = logging.getLogger('cmc_official_omni')
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    entry.omniquant(lm, qargs, [(row[None],) for row in ids], None, None, logger)
    for block in model.model.layers:
        del block.forward  # Restore the native HF tensor-returning forward.
        for module in block.modules():
            if isinstance(module, linear_class):
                module.set_quant_state(False, False)
                module.use_temporary_parameter = False
    return {"optimizations": ["official_learnable_weight_clipping", "official_block_reconstruction_adamw"],
            "let": False, "let_reason": "Author README weight-only W4A16 preset uses LWC, not W4A4 LET",
            "epochs": args.epochs, "lwc_lr": args.lwc_lr, "group_size": qargs.group_size,
            "official_sources": [code.provenance()], "storage": "dequantized_float", "packed": False,
            "compatibility": ["native HF attention/RoPE; author QuantLinear and OmniLlamaRMSNorm", "disable .pth parameter saves",
                              "isolated imports and console-only colored output"], "saved_parameters": False}
