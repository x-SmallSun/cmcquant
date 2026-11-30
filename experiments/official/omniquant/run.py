"""omniquant: independent author-method CLI; no model weight files are saved."""
import argparse
from experiments.official.common import parser as common_parser, run
from experiments.official.omniquant.adapter import quantize_omniquant
from experiments.official._source import finalize_evaluation_dtype

def parser():
    p = common_parser()
    p.description = __doc__
    p.set_defaults(method='omniquant', quant_dtype='float16')
    p.set_defaults(let=False)
    p.add_argument('--group-size', type=int, default=128)
    p.add_argument('--quant-dtype', default='float16', choices=['float16','bfloat16','float32'])
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lwc-lr', type=float, default=.01)
    return p

def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.group_size < 1:
        p.error('group-size must be positive')
    if args.epochs < 1 or args.lwc_lr <= 0:
        p.error('epochs and lwc-lr must be positive')
    return run(args, quantize_omniquant, finalize_model=finalize_evaluation_dtype)

if __name__ == '__main__':
    main()
