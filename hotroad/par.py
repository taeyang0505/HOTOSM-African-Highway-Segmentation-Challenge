"""Process pools for the CPU-side work (post-processing, scoring)."""
from __future__ import annotations

import os
from contextlib import contextmanager
from multiprocessing import Pool

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@contextmanager
def worker_pool(workers: int):
    """Pool whose workers run single-threaded maths libraries.

    Without this every worker starts its own BLAS/OpenMP thread team and the machine
    spends most of its time switching between them (measured: 10 workers were ~5x slower)."""
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update({k: "1" for k in _THREAD_VARS})
    try:
        with Pool(workers) as pool:
            yield pool
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
