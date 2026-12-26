"""Apply the same sealed-camera evaluator to a second non-query registration scale."""
from unittest.mock import patch
import torch
import cv2
import sys
from experiments.v3aa_support import TARGET,PUB
from experiments import v3aa_views as views


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    cv2.setNumThreads(1)
    destination = PUB/"denser"
    destination.mkdir(exist_ok=True)
    with torch.inference_mode(),patch.multiple(views,ROOT=TARGET/"denser",PUB=destination):
        if sys.argv[1]=="collect":
            views.collect()
        else:
            views.run(int(sys.argv[1]))
