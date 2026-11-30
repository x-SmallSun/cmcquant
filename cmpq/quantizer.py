"""CMPQ v4：输入通道2/3/4-bit分配、逐通道K-means和两次离群值保护。

PyTorch weight[out,in]的列对应论文W[in,out]的行。参考论文，无可核实官方代码。
来源：https://arxiv.org/html/2410.13056v4
"""

import math
from numbers import Real

import torch

from aaac._common import positive_int, validate_weight_energy


def validate_options(average_bits=3.0,max_iters=50,tol=1e-5,channel_batch_size=64,
                     activation_outlier_fraction=.0045,quantization_outlier_fraction=.0005):
    if isinstance(average_bits,bool) or not isinstance(average_bits,Real) or not math.isfinite(average_bits) or not 2<=average_bits<=4:
        raise ValueError('CMPQ average_bits应为[2,4]内的有限数，可为小数。')
    positive_int(max_iters,'max_iters')
    positive_int(channel_batch_size,'channel_batch_size')
    if isinstance(tol,bool) or not isinstance(tol,Real) or not math.isfinite(tol) or tol<0:
        raise ValueError('tol应为非负有限数。')
    for name,value in (('activation_outlier_fraction',activation_outlier_fraction),
                       ('quantization_outlier_fraction',quantization_outlier_fraction)):
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or not 0<=value<1:
            raise ValueError(f'{name}应为[0,1)的比例，不是百分数。')
    if activation_outlier_fraction+quantization_outlier_fraction>=1:
        raise ValueError('两类离群值比例之和应小于1。')


@torch.no_grad()
def allocate_channel_bits(activation_norm,average_bits=3.0):
    validate_options(average_bits)
    values=torch.as_tensor(activation_norm,dtype=torch.float64)
    if values.ndim!=1 or not values.numel() or not torch.isfinite(values).all().item() or (values<0).any().item():
        raise ValueError('activation_norm应为有限非负一维通道L2范数。')
    bits=torch.full(values.shape,3,device=values.device,dtype=torch.uint8)
    # 端点明确使用统一2/4-bit，避免严格分位数不等式在端点留下一个额外3-bit通道。
    if average_bits==2:bits.fill_(2)
    elif average_bits==4:bits.fill_(4)
    elif average_bits>3:
        threshold=torch.quantile(values,4-float(average_bits))
        bits[values>threshold]=4
    elif average_bits<3:
        threshold=torch.quantile(values,3-float(average_bits))
        bits[values<threshold]=2
    else:
        lower,upper=torch.quantile(values,torch.tensor([.01,.99],device=values.device,dtype=torch.float64))
        bits[values<lower]=2
        bits[values>upper]=4
    return bits


def _fit_channels(values,valid,k,max_iters,tol):
    """并行求解每个输入通道的独立一维K-means；valid=False的离群点不参与拟合。"""
    counts=valid.sum(dim=1)
    ordered=torch.where(valid,values,torch.inf).sort(dim=1).values
    ordered=torch.where(counts[:,None]>0,ordered,0)
    q=(torch.arange(k,device=values.device,dtype=torch.float64)+.5)/k
    locations=(counts[:,None]-1).clamp_min(0).double()*q
    lower,upper=locations.floor().long(),locations.ceil().long()
    fraction=(locations-lower).float()
    centers=ordered.gather(1,lower)*(1-fraction)+ordered.gather(1,upper)*fraction
    used=0
    mass=valid.double()
    for _ in range(max_iters):
        labels=torch.searchsorted(((centers[:,:-1]+centers[:,1:])/2).contiguous(),values.contiguous(),right=False)
        sums=torch.zeros_like(centers,dtype=torch.float64)
        numbers=torch.zeros_like(sums)
        sums.scatter_add_(1,labels,values.double()*mass)
        numbers.scatter_add_(1,labels,mass)
        updated=torch.where(numbers>0,sums/numbers.clamp_min(1),centers.double()).float().sort(dim=1).values
        shift=(updated-centers).abs().max().item()
        centers=updated
        used+=1
        if shift<=tol:break
    labels=torch.searchsorted(((centers[:,:-1]+centers[:,1:])/2).contiguous(),values.contiguous(),right=False)
    reconstructed=torch.where(valid,centers.gather(1,labels),0)
    return reconstructed,labels.to(torch.uint8),centers,used


def _stable_largest_indices(values,count):
    if count==0:return torch.empty(0,device=values.device,dtype=torch.long)
    flattened=values.flatten()
    threshold=torch.topk(flattened,count,sorted=True).values[-1]
    greater=torch.nonzero(flattened>threshold,as_tuple=False).flatten()
    equal=torch.nonzero(flattened==threshold,as_tuple=False).flatten()[:count-greater.numel()]
    return torch.cat([greater,equal])


@torch.no_grad()
def quantize_weight_cmpq(weight,input_energy,*,average_bits=3.0,max_iters=50,tol=1e-5,
                         channel_batch_size=64,activation_outlier_fraction=.0045,
                         quantization_outlier_fraction=.0005,return_state=False):
    """返回(反量化浮点权重,JSON统计)；可额外返回未打包码本/离群值状态。"""
    validate_options(average_bits,max_iters,tol,channel_batch_size,activation_outlier_fraction,quantization_outlier_fraction)
    values,energy=validate_weight_energy(weight,input_energy)
    rows,columns=values.shape
    norms=energy.sqrt()
    bits=allocate_channel_bits(norms,average_bits).to(weight.device)
    activation_count=math.floor(columns*activation_outlier_fraction)
    activation_columns=torch.argsort(norms,descending=True,stable=True)[:activation_count]
    outlier_mask=torch.zeros_like(values,dtype=torch.bool)
    outlier_mask[:,activation_columns]=True
    activation_mask=outlier_mask.clone()

    def fit(mask,need_state):
        quantized=torch.zeros_like(values)
        codes=torch.zeros_like(values,dtype=torch.uint8) if need_state else None
        books=torch.zeros((columns,16),device=weight.device,dtype=torch.float32) if need_state else None
        iterations=[]
        for bit in (2,3,4):
            selected=torch.nonzero((bits==bit)&(~mask.all(dim=0)),as_tuple=False).flatten()
            for start in range(0,selected.numel(),channel_batch_size):
                current=selected[start:start+channel_batch_size]
                source=values.index_select(1,current).T.contiguous()
                valid=(~mask.index_select(1,current)).T.contiguous()
                q,index,centers,used=_fit_channels(source,valid,2**bit,max_iters,tol)
                quantized[:,current]=q.T
                if need_state:
                    codes[:,current]=index.T
                    books[current,:2**bit]=centers
                iterations.append(used)
        return quantized,codes,books,iterations

    provisional,_,_,first_iterations=fit(outlier_mask,False)
    requested_quantization_count=math.floor(values.numel()*quantization_outlier_fraction)
    quantization_count=min(requested_quantization_count,values.numel()-rows*activation_count)
    errors=(values-provisional).abs()
    errors.masked_fill_(activation_mask,-torch.inf)
    quantization_indices=_stable_largest_indices(errors,quantization_count)
    outlier_mask.flatten()[quantization_indices]=True
    del provisional,errors,activation_mask
    quantized,codes,books,second_iterations=fit(outlier_mask,return_state)
    # 两类离群值不进入最终码本拟合；恢复值按论文保存在FP16域。
    originals=values[outlier_mask].to(torch.float16)
    if not torch.isfinite(originals).all().item():
        raise ValueError('CMPQ离群值无法由FP16表示。')
    quantized[outlier_mask]=originals.float()
    result=quantized.to(weight.dtype)
    if not torch.isfinite(result).all().item():raise FloatingPointError('CMPQ输出含NaN/Inf。')
    dense_counts=(~outlier_mask).sum(dim=0).double()
    dense_count=int(dense_counts.sum().item())
    dense_bits=(dense_counts*bits.double()).sum().item()
    sizes=[value for value in first_iterations+second_iterations]
    info={'method':'cmpq','implementation':'paper_reference','paper_url':'https://arxiv.org/html/2410.13056v4',
        'n_bit':float(average_bits),'weight_shape':list(weight.shape),'channel_axis':'input_column_of_torch_weight',
        'column_bits':bits.cpu().tolist(),'average_allocated_channel_bits':bits.double().mean().item(),
        'regular_weight_count':dense_count,'regular_index_bits':dense_bits,
        'average_regular_weight_bits':dense_bits/dense_count if dense_count else None,
        'activation_outlier_fraction':float(activation_outlier_fraction),'quantization_outlier_fraction':float(quantization_outlier_fraction),
        'activation_outlier_columns':activation_columns.cpu().tolist(),'activation_outlier_weights':rows*activation_count,
        'quantization_outlier_weights':quantization_count,'total_outlier_weights':int(outlier_mask.sum().item()),
        'actual_outlier_fraction':outlier_mask.double().mean().item(),'outlier_value_dtype':'float16',
        'regular_plus_outlier_value_bpw':(dense_bits+16*int(outlier_mask.sum().item()))/values.numel(),
        'max_iters':max_iters,'tol':float(tol),'channel_batch_size':channel_batch_size,
        'max_kmeans_iterations_used':max(sizes) if sizes else 0,
        'weight_mse':(values-result.float()).square().mean(dtype=torch.float64).item(),
        'storage':'dequantized_float','packed':False,'codebook_granularity':'one_codebook_per_input_channel',
        'implementation_notes':['paper-reference, not author code; K-means uses deterministic midpoint quantiles',
            'outlier counts rounded down; equal activation norms use stable original-column order',
            'strict interior bit-allocation quantiles; endpoints 2/4 explicitly uniform',
            'reported value bpw excludes codebook/sparse-index/metadata overhead; model storage remains float']}
    if return_state:
        indices=torch.nonzero(outlier_mask.flatten(),as_tuple=False).flatten()
        state={'codes':codes,'codebooks':books,'column_bits':bits,'outlier_indices':indices,
               'outlier_values':originals,'shape':list(weight.shape)}
        return result,info,state
    return result,info


@torch.no_grad()
def decode_cmpq_state(state):
    codes=state['codes'].long()
    columns=torch.arange(codes.shape[1],device=codes.device)[None,:].expand_as(codes)
    values=state['codebooks'][columns,codes].clone()
    values.flatten()[state['outlier_indices']]=state['outlier_values'].float()
    return values.reshape(state['shape'])
