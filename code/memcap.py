"""Optional cap on this process's share of GPU memory, so that two jobs on one card cannot starve each other:
ES250_MEM_FRACTION=0.48 python ...   (set by the job list for jobs that share a GPU)."""
import os
import torch


def apply():
    f = os.environ.get("ES250_MEM_FRACTION")
    if f and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(f))
