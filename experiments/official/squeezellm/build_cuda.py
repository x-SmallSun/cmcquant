"""Build author SqueezeLLM CUDA sources without changing the author checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-api',action='store_true',help='Diagnostic build with unchanged legacy PyTorch APIs')
    parser.add_argument('--cuda-home',default='/usr/local/cuda-12.8')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    original=root/'SqueezeLLM-official/squeezellm'
    cache=root/'cache/extensions/squeezellm'
    source=cache/'source';build=cache/'build';binary=cache/'lib'
    for p in (source,build,binary): p.mkdir(parents=True,exist_ok=True)
    changes=[];hashes={};adapted={}
    for filename in ('setup_cuda.py','quant_cuda.cpp','quant_cuda_kernel.cu'):
        raw=(original/filename).read_bytes()
        hashes[filename]=hashlib.sha256(raw).hexdigest()
        text=raw.decode()
        if filename.endswith('.cu') and not args.original_api:
            count=text.count('mat.type()')
            text=text.replace('mat.type()','mat.scalar_type()')
            if count: changes.append({'file':filename,'replacement':'mat.type() -> mat.scalar_type()','count':count,'reason':'PyTorch AT_DISPATCH scalar type API compatibility'})
        (source/filename).write_text(text)
        adapted[filename]=hashlib.sha256(text.encode()).hexdigest()
    env=os.environ.copy()
    env.update(CUDA_HOME=args.cuda_home,PATH=args.cuda_home+'/bin:'+env.get('PATH',''),
               TORCH_CUDA_ARCH_LIST='8.9+PTX',MAX_JOBS='1',PYTHONDONTWRITEBYTECODE='1')
    command=[sys.executable,'-B',str(source/'setup_cuda.py'),'build_ext',
             '--build-lib',str(binary),'--build-temp',str(build)]
    started=time.time()
    log=cache/'build.log'
    print('Building official CUDA sources; log='+str(log),flush=True)
    with log.open('w') as stream:
        result=subprocess.run(command,cwd=source,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-45:]),flush=True)
        raise SystemExit(result.returncode)
    import torch
    outputs=list(binary.glob('quant_cuda*.so'))
    assert len(outputs)==1,outputs
    manifest={'original_sources':hashes,'build_sources':adapted,'api_changes':changes,
              'binary':str(outputs[0]),'binary_sha256':hashlib.sha256(outputs[0].read_bytes()).hexdigest(),
              'torch_version':str(torch.__version__),'torch_cuda':torch.version.cuda,
              'python_version':sys.version,'cuda_home':args.cuda_home,'cuda_arch_list':env['TORCH_CUDA_ARCH_LIST'],
              'elapsed_seconds':time.time()-started,'kernel_math_changed':False}
    (cache/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__': main()

