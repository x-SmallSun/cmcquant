"""Load the isolated author CUDA extension; never fall back to dense GEMM."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch

_loaded=None

def load_backend():
    global _loaded
    if _loaded is not None:
        return _loaded
    root=Path(__file__).resolve().parents[3]
    manifest_path=root/'cache/extensions/squeezellm/manifest.json'
    if not manifest_path.exists():
        raise RuntimeError('Build the official CUDA extension first: python -m experiments.official.squeezellm.build_cuda')
    manifest=json.loads(manifest_path.read_text())
    if manifest['torch_version'] != str(torch.__version__):
        raise RuntimeError('SqueezeLLM CUDA was built for a different PyTorch; rebuild it')
    binary=Path(manifest['binary'])
    if not binary.is_file() or hashlib.sha256(binary.read_bytes()).hexdigest()!=manifest['binary_sha256']:
        raise RuntimeError('SqueezeLLM CUDA binary is missing or changed; rebuild it')
    for name,digest in manifest['original_sources'].items():
        original=root/'SqueezeLLM-official/squeezellm'/name
        if hashlib.sha256(original.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Author CUDA sources changed; rebuild the extension')
    existing=sys.modules.get('quant_cuda')
    if existing is not None:
        if Path(existing.__file__).resolve()!=binary.resolve():
            raise RuntimeError('Another quant_cuda extension is loaded; run SqueezeLLM in its own Python process')
        module=existing
    else:
        spec=importlib.util.spec_from_file_location('quant_cuda',str(binary))
        module=importlib.util.module_from_spec(spec)
        sys.modules['quant_cuda']=module
        spec.loader.exec_module(module)
    _loaded=module,manifest
    return _loaded

