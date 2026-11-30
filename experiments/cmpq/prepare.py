"""CMPQ独立准备入口，默认只保存JSON。"""

from cmpq.model_quant import quantize_model_cmpq
from experiments.aaac.experiment import run_experiment


def prepare_model(model,calibration_ids,args,device):
    return quantize_model_cmpq(model,calibration_ids,device=device,batch_size=args.batch_size,
        average_bits=args.n_bit,max_iters=args.max_iters,tol=args.tol,channel_batch_size=args.channel_batch_size,
        activation_outlier_fraction=args.activation_outlier_fraction,
        quantization_outlier_fraction=args.quantization_outlier_fraction)


def main(argv=None):
    return run_experiment('cmpq',prepare_model,evaluate=False,argv=argv)


if __name__=='__main__':main()
