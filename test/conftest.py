import os

# pyarrow 25's default (mimalloc) memory pool: after test_DEM_block_stats reads its
# GeoParquet files, numpy allocations and file opens in later tests
# (test_lagrangian_frame, after test_fine_grid_file) failed with MemoryError, with
# memory to spare.  The system pool avoids it; it must be chosen before pyarrow is
# imported.
os.environ.setdefault('ARROW_DEFAULT_MEMORY_POOL', 'system')
