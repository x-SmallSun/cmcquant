"""AAAC在内存准备并评测PPL，或读取显式保存过的模型。"""

from experiments.aaac.prepare import prepare_model
from experiments.aaac.experiment import run_experiment


def main(argv=None):
    return run_experiment('aaac',prepare_model,evaluate=True,argv=argv)


if __name__=='__main__':main()
