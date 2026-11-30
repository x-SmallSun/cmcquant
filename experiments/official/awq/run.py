"""awq: independent author-method CLI; no model weight files are saved."""
import argparse
from experiments.official.common import parser as common_parser, run
from experiments.official.awq.adapter import quantize_awq
from experiments.official._source import finalize_evaluation_dtype

def parser():
    p = common_parser()
    p.description = __doc__
    p.set_defaults(method='awq', quant_dtype='float16')
    p.add_argument('--group-size', type=int, default=128)
    p.add_argument('--quant-dtype', default='float16', choices=['float16','bfloat16','float32'])
    return p

def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.group_size < 1:
        p.error('group-size must be positive')
    return run(args, quantize_awq, finalize_model=finalize_evaluation_dtype)

if __name__ == '__main__':
    main()
