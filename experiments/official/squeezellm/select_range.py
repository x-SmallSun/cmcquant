"""Select the author's IQR RANGE by a weight-only magnitude percentage.

No PPL search and no change to author extraction or clustering functions.
"""
import math
import numpy as np
import torch


def _histogram(weight):
    weight=weight.detach().cpu().contiguous()
    if weight.dtype==torch.bfloat16:
        codes=weight.view(torch.int16).numpy().view(np.uint16).reshape(-1)
        counts=np.zeros(65536,dtype=np.int64)
        for start in range(0,codes.size,1_000_000):
            counts+=np.bincount(codes[start:start+1_000_000].astype(np.int64),minlength=65536)
        used=np.flatnonzero(counts)
        values=torch.from_numpy(used.astype(np.uint16)).view(torch.bfloat16).float().numpy()
        order=np.argsort(values)
        return values[order],counts[used][order]
    values,counts=np.unique(weight.float().numpy(),return_counts=True)
    return values,counts


def _quantile(values,counts,q):
    cumulative=np.cumsum(counts)
    rank=(int(cumulative[-1])-1)*q
    lower=int(math.floor(rank));upper=int(math.ceil(rank))
    left=float(values[np.searchsorted(cumulative,lower,side='right')])
    right=float(values[np.searchsorted(cumulative,upper,side='right')])
    return left+(rank-lower)*(right-left)


def select_outlier_range(targets,target_percent,iterations=40):
    if not math.isfinite(target_percent) or not 0<target_percent<100:
        raise ValueError('target-magnitude-percent must lie between 0 and 100')
    summaries=[];total=0
    for name,layer in targets:
        values,counts=_histogram(layer.weight)
        if not np.isfinite(values).all(): raise ValueError(f'{name}: nonfinite weight')
        q1=_quantile(values,counts,.25);q3=_quantile(values,counts,.75)
        magnitude,inverse=np.unique(np.abs(values),return_inverse=True)
        frequency=np.bincount(inverse,weights=counts).astype(np.int64)
        tails=np.r_[np.cumsum(frequency[::-1],dtype=np.int64)[::-1],np.int64(0)]
        summaries.append((name,q1,q3,magnitude,tails))
        total+=int(counts.sum())
    if not total: raise ValueError('No quantizable weights')
    budget=math.floor(total*target_percent/100)

    def evaluate(ratio):
        count=0
        for _,q1,q3,magnitude,tails in summaries:
            # Match author threshold math and the FP32 comparison in remove_outliers.
            threshold=np.float32(max(abs(q1-ratio*(q3-q1)),abs(q3+ratio*(q3-q1))))
            count+=int(tails[np.searchsorted(magnitude,threshold,side='left')])
        return count

    low=0.;high=1.
    if evaluate(low)<=budget: high=0.
    else:
        for _ in range(64):
            if evaluate(high)<=budget: break
            high*=2
        else: raise ValueError('IQR range cannot reach magnitude target')
        for _ in range(iterations):
            middle=(low+high)/2
            if evaluate(middle)<=budget: high=middle
            else: low=middle
    count=evaluate(high)
    return high,{'rule':'select_author_IQR_range_without_PPL_search',
        'target_magnitude_percent':target_percent,'actual_magnitude_percent':100*count/total,
        'outlier_range':high,'magnitude_count':count,'total_weights':total,
        'rounding':'not_exceeding_magnitude_target; ties may leave a small gap',
        'sensitive_percent_is_separate':True,'total_sparse_percent':'measured union, not sum of duplicate positions'}

