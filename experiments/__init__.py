"""Experiments of the report. Run from the repository root: `python -m experiments.<script>`."""
import os

# One BLAS thread per process (parallelism is across processes). Must be set before numpy is
# imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"
