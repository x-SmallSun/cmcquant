"""CMPQ在内存准备并评测PPL，或读取显式保存过的模型。"""

from experiments.cmpq.prepare import prepare_model
from experiments.aaac.experiment import run_experiment


def main(argv=None):
    return run_experiment('cmpq',prepare_model,evaluate=True,argv=argv)


if __name__=='__main__':main()
