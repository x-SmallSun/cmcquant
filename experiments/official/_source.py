"""Author-source import compatibility and shared tensor I/O only."""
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

REPOSITORIES = {
    "gptq": ("gptq-official", "https://github.com/IST-DASLab/gptq"),
    "awq": ("llm-awq-official", "https://github.com/mit-han-lab/llm-awq"),
    "omni": ("OmniQuant-official", "https://github.com/OpenGVLab/OmniQuant"),
    "sq": ("SqueezeLLM-official", "https://github.com/SqueezeAILab/SqueezeLLM"),
    "grad": ("SqueezeLLM-gradients-official", "https://github.com/kssteven418/SqueezeLLM-gradients"),
}

def _first(output):
    return output[0] if isinstance(output, (tuple, list)) else output

def _batched_forward(block, x, **kwargs):
    # AWQ's search objective is unchanged; split the sample batch so N=128,
    # L=2048 does not allocate a single enormous attention matrix.
    outputs = []
    for start in range(x.shape[0]):
        def slice_value(value):
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == x.shape[0]:
                return value[start:start+1]
            if isinstance(value, tuple):
                return tuple(slice_value(item) for item in value)
            return value
        sliced = {key: slice_value(value) for key, value in kwargs.items()}
        outputs.append(_first(block(x[start:start+1], **sliced)))
    return torch.cat(outputs, dim=0)

class _Rewrite(ast.NodeTransformer):
    def __init__(self, owner, relative):
        self.owner, self.relative = owner, relative

    def mapped(self, name):
        for old, new in self.owner.mapping.items():
            if name == old or name.startswith(old + "."):
                return new + name[len(old):]
        return name

    def visit_Import(self, node):
        aliases = []
        for item in node.names:
            name = self.mapped(item.name)
            aliases.append(ast.alias(name=name, asname=item.asname or (item.name.split('.')[0] if name != item.name else None)))
        node.names = aliases
        return node

    def visit_ImportFrom(self, node):
        if not node.level and node.module:
            node.module = self.mapped(node.module)
        return node

    def visit_Attribute(self, node):
        if self.owner.key == "omni" and ast.unparse(node) == "torch.cuda.amp.autocast":
            return ast.Name(id="_autocast", ctx=ast.Load())
        return self.generic_visit(node)

    def visit_Call(self, node):
        original = ast.unparse(node.func)
        node = self.generic_visit(node)
        if self.owner.key == "awq":
            if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
                node.func.attr = "to"
                node.args = [ast.Name(id="_ptq_device", ctx=ast.Load())]
                node.keywords = []
            if self.relative == "quantize/auto_scale.py" and original == "block":
                node.func = ast.Name(id="_batched_forward", ctx=ast.Load())
                node.args.insert(0, ast.Name(id="block", ctx=ast.Load()))
            if self.relative == "quantize/auto_scale.py" and original == "v.cpu":
                node = ast.Call(func=ast.Attribute(value=node, attr="clone", ctx=ast.Load()), args=[], keywords=[])
        if self.owner.key == "gptq":
            if original == "torch.cuda.synchronize":
                node.func = ast.Name(id="_synchronize", ctx=ast.Load())
            if self.relative == "llama.py" and original == "layer":
                node.keywords = [ast.keyword(arg=None, value=ast.Subscript(
                    value=ast.Name(id="cache", ctx=ast.Load()), slice=ast.Constant("forward_kwargs"), ctx=ast.Load()))]
        if self.owner.key == "omni":
            if original == "torch.save":
                node.func = ast.Name(id="_skip_parameter_save", ctx=ast.Load())
            elif original == "pdb.set_trace":
                node.func = ast.Name(id="_nonfinite_error", ctx=ast.Load())
            elif original == "torch.cuda.max_memory_allocated":
                node.func = ast.Name(id="_max_memory", ctx=ast.Load())
            elif original == "torch.cuda.amp.autocast":
                node.func = ast.Name(id="_autocast", ctx=ast.Load())
        if self.owner.key == 'sq' and self.relative == 'squeezellm/quant.py' and original == 'self.bias.clone':
            # Author CUDA single-vector output buffer must be FP32, including Qwen biases.
            node = ast.parse('self.bias.float().clone()', mode='eval').body
        if self.owner.key == "sq" and self.relative == "quantization/nuq.py" and original == "np.cast['byte']":
            node.func = ast.Name(id="_byte_labels", ctx=ast.Load())
        return node

    def visit_ClassDef(self, node):
        node = self.generic_visit(node)
        if self.owner.key in ('gptq','omni') and node.name == 'Catcher':
            for definition in node.body:
                if isinstance(definition, ast.FunctionDef) and definition.name == '__init__':
                    definition.body.append(ast.parse("self.attention_type = getattr(module, 'attention_type', 'full_attention')").body[0])
        if self.owner.key == "gptq" and self.relative == "llama.py" and node.name == "Catcher":
            for definition in node.body:
                if isinstance(definition, ast.FunctionDef) and definition.name == "forward":
                    definition.body.insert(0, ast.parse("cache['forward_kwargs'] = dict(kwargs)").body[0])
        return node

    def visit_BinOp(self, node):
        node = self.generic_visit(node)
        if (self.owner.key == "awq" and self.relative == "quantize/auto_clip.py"
                and isinstance(node.op, ast.FloorDiv) and ast.unparse(node) == "input_feat.shape[1] // n_sample_token"):
            return ast.Call(func=ast.Name(id="max", ctx=ast.Load()), args=[ast.Constant(1), node], keywords=[])
        return node

class OfficialCode(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Namespace imports and compatibility-only edits; record original SHA256."""
    def __init__(self, project_root, key, device):
        folder, self.url = REPOSITORIES[key]
        self.repo = Path(project_root) / folder
        if not self.repo.is_dir():
            raise FileNotFoundError(self.repo)
        self.key, self.device = key, torch.device(device)
        self.base = self.repo / "awq" if key == "awq" else self.repo
        self.prefix = "_cmc_official_" + key
        for name in list(sys.modules):
            if name == self.prefix or name.startswith(self.prefix + '.'):
                del sys.modules[name]
        targets = {"awq": ["awq"], "gptq": ["quant", "gptq", "modelutils"],
                   "omni": ["quantize", "models", "utils"], "sq": ["squeezellm"], "grad": []}[key]
        self.mapping = {name: self.prefix + ("" if name == "awq" else "." + name) for name in targets}
        self.sources = {}
        self.omni_losses = []
        sys.meta_path.insert(0, self)

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.prefix and not fullname.startswith(self.prefix + "."):
            return None
        relative = fullname[len(self.prefix):].lstrip('.').replace('.', '/')
        directory = self.base / relative
        filename = self.base / (relative + '.py')
        if directory.is_dir():
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        if filename.is_file():
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        relative = module.__name__[len(self.prefix):].lstrip('.').replace('.', '/')
        if (self.base / relative).is_dir():
            # Inference-only package __init__ imports may require optional CUDA
            # extensions, unrelated to quantization; use a namespace package.
            module.__path__ = [str(self.base / relative)]
            return
        relative += '.py'
        source = self.base / relative
        raw = source.read_bytes()
        self.sources[str(source.relative_to(self.repo))] = hashlib.sha256(raw).hexdigest()
        tree = ast.parse(raw, filename=str(source))
        if self.key == "awq" and relative == "quantize/qmodule.py":
            tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ScaledActivation"]
        elif self.key == "gptq" and relative == "llama.py":
            tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                         or isinstance(node, ast.FunctionDef) and node.name == "llama_sequential"]
        elif self.key == "gptq" and relative == "quant.py":
            tree.body = [node for node in tree.body if not (isinstance(node, ast.Try)
                         and any(isinstance(item, ast.Import) and any(alias.name == 'quant_cuda' for alias in item.names)
                                 for item in node.body))]
        elif self.key == "sq" and relative == "quantization/nuq.py":
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "kmeans_fit"]
        elif self.key == "sq" and relative == "squeezellm/quant.py":
            tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                         and node.name in ("round_to_nearest_pole_sim", "QuantLinearLUT")]
        elif self.key == "grad" and relative == "run.py":
            hook = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "square_grad_hook")
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_modules"] + [hook]
        elif self.key == "omni" and relative == "quantize/omniquant.py":
            tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom)
                         and node.module in ("models.int_llama_layer", "models.int_opt_layer", "models.int_falcon_layer"))]
            tree.body = [node for node in tree.body if not (isinstance(node, ast.Try)
                         and any(isinstance(item, ast.Import) and any(alias.name.startswith('auto_gptq') for alias in item.names)
                                 for item in node.body))]
        elif self.key == "omni" and relative == "utils.py":
            tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.module == "termcolor")]
        elif self.key == "awq" and relative == "quantize/auto_scale.py":
            # BloomGelu was removed from recent Transformers; it is unused by
            # this Llama/Qwen adapter. Do not import an unrelated architecture.
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == "transformers.models.bloom.modeling_bloom":
                    node.names = [item for item in node.names if item.name != "BloomGelu"]
        tree = ast.fix_missing_locations(_Rewrite(self, relative).visit(tree))
        def synchronize():
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
        def nonfinite():
            raise FloatingPointError("Official OmniQuant reconstruction loss became non-finite")
        def skip_save(*args, **kwargs):
            return None
        module.__dict__.update({
            "torch": torch, "nn": nn, "np": np, "math": __import__('math'),
            "_ptq_device": self.device, "_batched_forward": _batched_forward,
            "_synchronize": synchronize, "_skip_parameter_save": skip_save,
            "_nonfinite_error": nonfinite,
            "_max_memory": lambda *args: torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else 0,
            "_autocast": lambda: torch.autocast('cuda', dtype=torch.float16) if self.device.type == 'cuda' else torch.autocast('cpu', dtype=torch.bfloat16),
            "colored": lambda text, *args, **kwargs: text,
            "BloomGelu": type("UnusedBloomGelu", (), {}),
            "_byte_labels": lambda labels: np.asarray(labels, dtype=np.int8),
        })
        if self.key == "sq" and relative == "quantization/nuq.py":
            from sklearn.cluster import KMeans
            module.KMeans = KMeans
        if self.key == 'sq' and relative == 'squeezellm/quant.py':
            from experiments.official.squeezellm.cuda_backend import load_backend
            module.quant_cuda, _ = load_backend()
        exec(compile(tree, str(source), 'exec'), module.__dict__)

    def load(self, name):
        return importlib.import_module(self.prefix + '.' + name)

    def provenance(self):
        # Reading .git locally needs no git executable or repository writes.
        head = self.repo / '.git' / 'HEAD'
        commit = head.read_text().strip() if head.exists() else None
        if commit and commit.startswith('ref: '):
            ref = commit[5:]
            ref_file = self.repo / '.git' / ref
            if ref_file.exists():
                commit = ref_file.read_text().strip()
            else:
                packed = self.repo / '.git' / 'packed-refs'
                commit = next((line.split()[0] for line in packed.read_text().splitlines()
                               if line.endswith(' ' + ref)), None) if packed.exists() else None
        return {"repository": str(self.repo), "url": self.url, "commit": commit,
                "source_sha256": dict(self.sources)}

class _Captured(Exception):
    pass

@torch.no_grad()
def capture_inputs(model, ids, device):
    layers = model.model.layers
    captured, kwargs_list = [], []
    original = layers[0]
    class Catcher(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_type = getattr(original, 'attention_type', 'full_attention')
        def forward(self, hidden_states, **kwargs):
            captured.append(hidden_states.detach().cpu())
            kwargs_list.append(kwargs)
            raise _Captured
    model.to(device)
    layers[0] = Catcher()
    try:
        for row in ids:
            try:
                model(input_ids=row[None].to(device), use_cache=False)
            except _Captured:
                pass
    finally:
        layers[0] = original
        model.cpu()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
    if len(captured) != len(ids):
        raise RuntimeError("First-block input collection was incomplete")
    return torch.cat(captured), kwargs_list[0]

def finalize_evaluation_dtype(model, dtype):
    """Keep native RoPE floating buffers at their original precision."""
    rotary = [(m, n, b.detach().clone()) for m in model.modules() if hasattr(m, 'inv_freq')
              for n, b in m.named_buffers(recurse=False) if b.is_floating_point()]
    model.to(dtype=getattr(torch, dtype))
    for module, key, value in rotary:
        setattr(module, key, value)
