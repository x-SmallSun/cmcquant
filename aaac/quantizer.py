"""AAAC v2 Algorithm 1的INT4布局参考实现；没有发现可核实的作者官方代码。

仅前向统计；两张每Linear共享的16中心表、选择组分配和激活能量加权Lloyd更新。
实现假设：每行scale组absmax，尺度默认FP16；论文未给出INT4尺度计算的完整代码。
来源：https://arxiv.org/html/2605.08692v2
"""

import torch

from aaac._common import positive_int, validate_weight_energy


def validate_options(n_bits=4, group_size=128, selection_size=16, outer_iters=3,
                     inner_iters=10, row_chunk_size=64, scale_dtype='float16'):
    if isinstance(n_bits, bool) or n_bits != 4:
        raise ValueError('本AAAC参考接口实现4-bit、16中心的INT4布局。')
    for name, value in (('group_size',group_size),('selection_size',selection_size),
                        ('outer_iters',outer_iters),('inner_iters',inner_iters),('row_chunk_size',row_chunk_size)):
        positive_int(value,name)
    if group_size % selection_size:
        raise ValueError('selection_size须整除group_size。')
    if scale_dtype not in ('float16','bfloat16','float32'):
        raise ValueError('scale_dtype应为float16、bfloat16或float32。')


def _encode(values, table):
    return torch.bucketize(values.contiguous(), (table[:-1]+table[1:])/2, right=False)


def _quantiles(values, probabilities):
    # torch.quantile有元素数限制；排序后线性插值，保持全量权重分位数而不悄悄抽样。
    sorted_values = values.flatten().sort().values
    locations = probabilities.double()*(sorted_values.numel()-1)
    lower, upper = locations.floor().long(), locations.ceil().long()
    return (sorted_values[lower].double()*(upper-locations)
            + sorted_values[upper].double()*(locations-lower)
            + torch.where(lower==upper,sorted_values[lower].double(),0)).float()


@torch.no_grad()
def quantize_weight_aaac(weight, input_energy, *, n_bits=4, group_size=128,
                         selection_size=16, outer_iters=3, inner_iters=10,
                         row_chunk_size=64, scale_dtype='float16', return_state=False):
    """返回(反量化浮点权重,JSON统计)；return_state=True时额外返回未打包码本状态。"""
    validate_options(n_bits,group_size,selection_size,outer_iters,inner_iters,row_chunk_size,scale_dtype)
    values, energy = validate_weight_energy(weight,input_energy)
    rows, columns = values.shape
    if columns % group_size:
        raise ValueError('AAAC输入列数须被group_size整除；本接口不填充尾组。')
    groups = values.reshape(rows,-1,group_size)
    dtype = {'float16':torch.float16,'bfloat16':torch.bfloat16,'float32':torch.float32}[scale_dtype]
    scales = groups.abs().amax(dim=-1,keepdim=True).to(dtype)
    if not torch.isfinite(scales).all().item():
        raise ValueError('组尺度溢出；可显式选择更宽的scale-dtype并记录该配置。')
    safe = torch.where(scales.float()>0,scales.float(),1)
    normalized = (groups/safe).reshape(rows,columns)
    normalized = torch.where(scales.float().expand_as(groups).reshape(rows,columns)>0,normalized,0)
    if energy.max().item()>0:
        energy = energy/energy.max()
    probabilities = torch.linspace(0,1,16,device=weight.device,dtype=torch.float64)
    shifted = 1/30+(1-1/30)*probabilities
    initial = _quantiles(normalized,torch.cat([probabilities,shifted])).reshape(2,16)
    tables = initial.clone()
    assignments = torch.zeros((rows,columns//selection_size),device=weight.device,dtype=torch.uint8)

    def assign(current, *, reconstruct=False):
        total = 0.0
        for start in range(0,rows,row_chunk_size):
            stop = min(start+row_chunk_size,rows)
            source = normalized[start:stop]
            codes0, codes1 = _encode(source,current[0]), _encode(source,current[1])
            err0 = ((source-current[0][codes0]).double().square()*energy).reshape(stop-start,-1,selection_size).sum(-1)
            err1 = ((source-current[1][codes1]).double().square()*energy).reshape(stop-start,-1,selection_size).sum(-1)
            selected = err1 < err0
            assignments[start:stop] = selected.to(torch.uint8)
            total += torch.minimum(err0,err1).sum().item()
            if reconstruct:
                selected = selected.repeat_interleave(selection_size,dim=1)
                final_codes[start:stop] = torch.where(selected,codes1,codes0).to(torch.uint8)
                decoded = torch.where(selected,current[1][codes1],current[0][codes0])
                restored[start:stop] = (decoded.reshape(stop-start,-1,group_size)*scales[start:stop].float()).reshape(stop-start,columns)
        return total

    history = []
    for outer in range(outer_iters):
        loss = assign(tables)
        for _ in range(inner_iters):
            masses = torch.zeros((2,16),device=weight.device,dtype=torch.float64)
            sums = torch.zeros_like(masses)
            for start in range(0,rows,row_chunk_size):
                stop = min(start+row_chunk_size,rows)
                source = normalized[start:stop]
                selected = assignments[start:stop].repeat_interleave(selection_size,dim=1)
                for table in (0,1):
                    codes = _encode(source,tables[table])
                    mass = (selected==table).double()*energy
                    masses[table].scatter_add_(0,codes.flatten(),mass.flatten())
                    sums[table].scatter_add_(0,codes.flatten(),(source.double()*mass).flatten())
            tables = torch.where(masses>0,sums/masses.clamp_min(torch.finfo(torch.float64).tiny),tables.double()).float().sort(dim=1).values
        history.append({'outer_iteration':outer+1,'assignment_weighted_normalized_sse':loss})
    # 论文最后先将表舍入BF16，再重新做选择组分配和最近邻编码。
    stored_tables = tables.to(torch.bfloat16)
    final_codes = torch.empty((rows,columns),device=weight.device,dtype=torch.uint8)
    restored = torch.empty_like(values)
    final_loss = assign(stored_tables.float(),reconstruct=True)
    result = restored.to(weight.dtype)
    if not torch.isfinite(result).all().item():
        raise FloatingPointError('AAAC输出含NaN/Inf。')
    mse = (values-result.float()).square().mean(dtype=torch.float64).item()
    selection_fraction = assignments.double().mean().item()
    info = {'method':'aaac','implementation':'paper_reference','paper_url':'https://arxiv.org/html/2605.08692v2',
        'n_bit':4,'weight_shape':list(weight.shape),'group_size':group_size,'selection_size':selection_size,
        'outer_iters':outer_iters,'inner_iters':inner_iters,'row_chunk_size':row_chunk_size,
        'scale_rule':'row_group_absmax','scale_dtype':scale_dtype,'table_storage_dtype':'bfloat16',
        'num_tables':2,'entries_per_table':16,'table_bytes_per_linear':64,
        'initial_tables':initial.cpu().tolist(),'final_tables':stored_tables.float().cpu().tolist(),
        'table_1_fraction':selection_fraction,'zero_energy_columns':int((energy==0).sum().item()),
        'final_weighted_normalized_sse':final_loss,'weight_mse':mse,'history':history,
        'selection_metadata_bpw':0.0 if selection_size==group_size else 1/selection_size,
        'quantiles_use_all_weights':True,'storage':'dequantized_float','packed':False,
        'implementation_notes':['INT4-layout reference; native NVFP4/FP8 kernels are not implemented',
                                'paper does not specify an executable INT4 scale rule; absmax used explicitly']}
    if return_state:
        signed = torch.where(assignments.bool().unsqueeze(-1),-scales,scales) if selection_size==group_size else scales
        state = {'codes':final_codes,'tables':stored_tables,'scales':signed,
                 'selection':None if selection_size==group_size else assignments.clone(),
                 'group_size':group_size,'selection_size':selection_size,'shape':list(weight.shape)}
        return result,info,state
    return result,info


@torch.no_grad()
def decode_aaac_state(state):
    """解码显式返回的未打包状态；同尺度/选择粒度时从尺度符号位恢复表号。"""
    codes,tables,scales = state['codes'].long(),state['tables'].float(),state['scales']
    selection = (torch.signbit(scales).squeeze(-1) if state['selection'] is None else state['selection'].bool())
    selected = selection.repeat_interleave(state['selection_size'],dim=1).long()
    values = tables[selected,codes]
    return (values.reshape(values.shape[0],-1,state['group_size'])*scales.abs().float()).reshape(state['shape'])
