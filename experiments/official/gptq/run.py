"""gptq: independent author-method CLI; no model weight files are saved."""
import argparse
from experiments.official.common import parser as common_parser, run
from experiments.official.gptq.adapter import quantize_gptq
from experiments.official._source import finalize_evaluation_dtype

def parser():
    p = common_parser()
    p.description = __doc__
    p.set_defaults(method='gptq', quant_dtype='float16')
    p.add_argument('--group-size', type=int, default=128)
    p.add_argument('--quant-dtype', default='float16', choices=['float16','bfloat16','float32'])
    p.add_argument('--damp', type=float, default=.01)
    p.add_argument('--act-order', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--true-sequential', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--static-groups', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--symmetric', action=argparse.BooleanOptionalAction, default=False)
    return p

def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.group_size < 1:
        p.error('group-size must be positive')
    if args.damp < 0:
        p.error('damp must be nonnegative')
    return run(args, quantize_gptq, finalize_model=finalize_evaluation_dtype)

if __name__ == '__main__':
    main()
