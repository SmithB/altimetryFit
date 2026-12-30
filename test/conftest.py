import os

# BLAS/OpenMP thread counts, as fit_altimetry.py and fit_DEM_bias.py set them
# (altimetryFit/set_threads.py, 1 by default; they do it only when run under
# those names).  Otherwise OpenBLAS starts a thread per core when numpy loads,
# reserving ~13 GB of address space on 96 cores, and arrow sizes its thread
# pool from OMP_NUM_THREADS.  These must be set before numpy is imported;
# OMP_NUM_THREADS=N in the environment runs the tests with N threads.
_threads = os.environ.get('OMP_NUM_THREADS', '1')
for _var in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_var, _threads)

# pyarrow 25's default (mimalloc) memory pool: after test_DEM_block_stats reads its
# GeoParquet files, numpy allocations and file opens in later tests
# (test_lagrangian_frame, after test_fine_grid_file) failed with MemoryError, with
# memory to spare.  The system pool avoids it; it must be chosen before pyarrow is
# imported.
os.environ.setdefault('ARROW_DEFAULT_MEMORY_POOL', 'system')
