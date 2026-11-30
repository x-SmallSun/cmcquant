"""AAAC独立准备入口，默认只保存JSON。"""

from aaac.model_quant import quantize_model_aaac
from experiments.aaac.experiment import run_experiment


def prepare_model(model,calibration_ids,args,device):
    return quantize_model_aaac(model,calibration_ids,device=device,batch_size=args.batch_size,
        n_bits=args.n_bit,group_size=args.group_size,selection_size=args.selection_size,
        outer_iters=args.outer_iters,inner_iters=args.inner_iters,row_chunk_size=args.row_chunk_size,
        scale_dtype=args.scale_dtype)


def main(argv=None):
    return run_experiment('aaac',prepare_model,evaluate=False,argv=argv)


if __name__=='__main__':main()
