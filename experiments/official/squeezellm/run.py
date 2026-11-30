"""squeezellm: independent author-method CLI; no model weight files are saved."""
import argparse
from experiments.official.common import parser as common_parser, run
from experiments.official.squeezellm.adapter import quantize_squeezellm
from experiments.official._source import finalize_evaluation_dtype

def parser():
    p = common_parser()
    p.description = __doc__
    p.set_defaults(method='squeezellm', quant_dtype='bfloat16')
    p.add_argument('--sensitivity-percent', type=float, default=.05)
    outliers = p.add_mutually_exclusive_group(required=True)
    outliers.add_argument('--outlier-range', type=float, help='Explicit author IQR RANGE')
    outliers.add_argument('--target-magnitude-percent', type=float, help='Select author RANGE by magnitude outlier percent, e.g. 0.4')
    p.add_argument('--kmeans-workers', type=int, default=4)
    return p

def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not 0 < args.sensitivity_percent < 100 or args.kmeans_workers < 1:
        p.error('Invalid sensitivity, IQR range or worker count')
    if args.outlier_range is not None and args.outlier_range <= 0:
        p.error('outlier-range must be positive')
    if args.target_magnitude_percent is not None and not 0 < args.target_magnitude_percent < 100:
        p.error('target-magnitude-percent must be between 0 and 100')
    if args.dtype != 'bfloat16':
        p.error('This Fisher entry keeps author BF16 gradients and common BF16 inference')
    if not args.device.startswith('cuda'):
        p.error('Official SqueezeLLM CUDA inference requires --device cuda:N')
    from experiments.official.squeezellm.cuda_backend import load_backend
    load_backend()
    return run(args, quantize_squeezellm, finalize_model=None)

if __name__ == '__main__':
    main()
