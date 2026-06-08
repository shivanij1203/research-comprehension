"""Pytest session configuration.

OpenMP duplicate-runtime guard. torch, faiss, and sklearn each link a
libomp; on macOS, loading more than one copy faults under inference
load. The observed crash was a SIGSEGV inside torch BERT layer_norm
while embedding the 40-question eval-regression run (the fault site was
torch.nn.functional.layer_norm, not faiss search). Setting these before
torch imports serializes OpenMP to one thread and tolerates the
duplicate runtime, which removes the fault.

These run at conftest import time, which pytest loads before any test
module and therefore before torch is imported. A fixture would run too
late: the OpenMP runtime fixes its thread config and reads
KMP_DUPLICATE_LIB_OK at load time. setdefault is used so an explicit
outer environment (for example a CI override) still wins.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
