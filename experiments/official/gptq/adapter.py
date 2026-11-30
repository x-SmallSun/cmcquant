"""gptq: author quantization core with recorded model compatibility."""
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
def quantize_gptq(model, ids, args, root, device):
    code = OfficialCode(root, 'gptq', device)
    entry = code.load('llama')
    entry.args = SimpleNamespace(nsamples=len(ids), true_sequential=args.true_sequential, wbits=args.n_bit,
        sym=args.symmetric, percdamp=args.damp, groupsize=args.group_size, act_order=args.act_order,
        static_groups=args.static_groups)
    model.seqlen = ids.shape[1]
    model.model.rotary_emb.to(device)
    quantizers = entry.llama_sequential(model, [(row[None],) for row in ids], torch.device(device))
    result = {"optimizations": (["official_hessian_feedback"] + (["activation_order"] if args.act_order else []) + (["true_sequential"] if args.true_sequential else [])),
              "group_size": args.group_size, "static_groups": args.static_groups, "damp": args.damp,
              "act_order": args.act_order, "true_sequential": args.true_sequential, "symmetric": args.symmetric,
              "official_sources": [code.provenance()], "quantized_linear_layers": len(quantizers),
              "compatibility": ["isolated imports", "capture and forward modern HF block kwargs"],
              "storage": "dequantized_float", "packed": False}
    del quantizers
    return result
