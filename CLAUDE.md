# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

altimetryFit fits smoothly-varying surfaces (elevation `z0` and elevation-change
`dz`/`dzdt`) to satellite/airborne altimetry data over Greenland and Antarctica.
It is a thin domain layer on top of two sibling repositories that are checked out
as siblings under `~/git_repos/` and installed in development mode:

- **LSsurf** (`~/git_repos/LSsurf`) — the actual least-squares surface-fitting
  engine (`smooth_fit`, `fd_grid`, `lin_op`, bias-model machinery). altimetryFit
  builds the inputs (data, masks, constraints, bias parameters) that get handed to
  `LSsurf.smooth_fit.smooth_fit`.
- **pointCollection** (`~/git_repos/pointCollection`, imported as `pc`) — data
  containers (`pc.data`, `pc.grid.data`, `pc.grid.mosaic`) and `geoIndex` files used
  for spatial queries against altimetry/DEM archives.
- **pointAdvection** (`~/git_repos/pointAdvection`) — used for Lagrangian
  (moving-reference-frame) advection of points along velocity fields.

Other optional dependencies: `pyTMD` (tide corrections) and `ATL11`
(geolocation bias calc) are imported only where they are used (`apply_tides`,
`read_optical_data` with an `xy_bias_file`).  When a fit will calculate tides
(a `--tide_mask_file` and freshly read data, not `-c` or rereads),
`fit_altimetry()` calls `apply_tides.check_tide_model` before reading data: it
fails on a missing tide model, a missing pyTMD, or model files missing from
`--tide_directory`.  `SMBcorr`
(firn/SMB corrections) is imported in a `try/except` block.  `geopandas` and
`gdal` (`osgeo`) are imported at module level, so they are required.

## Commands

Install in editable mode (matches how the sibling repos are normally set up):
```
pip install -e .
pip install -e ".[dev]"   # adds flake8, pytest
pip install -e ".[all]"   # adds gdal, notebook, shapely
```

Run tests (pytest config in `pyproject.toml` points at a `test/` directory and
`test*.py` files — note the repo currently has stray top-level `test.py` and
`altimetryFit/test_surfaceModel.py` scripts that are exploratory/manual rather than
real pytest suites):
```
pytest
pytest path/to/test_file.py::test_name   # single test
```

Lint:
```
flake8
```

### Running a fit

`fit_altimetry.py` is the main entry point (also installed as a console script).
It is normally invoked with an `@file` argument syntax (argparse
`fromfile_prefix_chars="@"`) to load shared default arguments from
`default_args/*.txt`, plus a per-tile `--xy0`:

```
fit_altimetry.py --xy0 425000 -2245000 --prelim \
    --base_directory fits/GL_200m_25m_qyr_hybrid_jitter_stripe/2021.5 \
    @default_args/temp.txt @default_args/2021.5.txt \
    --THREADS=4 --DEM_dt_min=0.125
```
(see `altimetryFit/debug_command_lines.txt` for a real example).

Key concepts in the args:
- `--GeoIndex_source_file`: JSON dict mapping data-type name (e.g. `ICESat2`,
  `DEM`, `POCA`) to `geoIndex.h5` glob patterns (see `default_args/*_GI_files_*.json`).
- `--prelim` / `--matched`: two-pass tiling workflow — `--prelim` produces
  independent tile fits; `--matched` reruns with `--prior_edge_args` so adjacent
  tiles are constrained to match at their edges (`prior_dirs` = `<base_directory>/prelim`).
- `--reread_file` / `-c/--calc_error_file`: re-load a previously saved fit's `/data`
  group instead of querying geoIndex files (used for re-fitting or
  error-only recomputation).
- `--t_crop t0,t1`: after the fit (and after the error calculation), crop the
  time-varying output grids (`dz`, `dzdt_lagN`, their sigmas) to `t0..t1`
  (`crop_grids_in_time`); lag grids keep the intervals inside the range, so the
  output matches a fit with `--time_span=t0,t1`.  `/data` is not cropped.  Used
  to fit a longer span (and a smaller `--DEM_t_buffer`) than the product span.
  `t0`, `t1` must be on the dz epochs and contain the reference epoch; an index
  `--reference_epoch` is counted from `t0`.  Error runs crop before
  interpolating fine-grid errors (`errors_to_fit_grids`).
- Edge matching (`--matched`, `LSsurf.match_priors.match_tile_edges`): each
  neighbor's constraint uses the neighbor's own reference time (the epoch where
  its `dz` and `sigma_dz` are zero, `prior_reference_time`), not this fit's.
- Continuing a fit: `--reread_file`/`-c` runs (matched fits, error runs) start
  from the saved state of the fit they read: `/data` carries `three_sigma_edit`,
  `sigma_extra` (used by `--sigma_extra_relax` on a one-iteration run) and
  `bias_edited` (data of edited biases, restored by `smooth_fit`), and
  `/meta` attribute `n_iterations` sets smooth_fit's `first_iteration`, so
  `--bias_nsigma_iteration` counts the earlier fit's iterations.  Corrections
  the first fit applied are not applied again: `lagrangian_ref_dem` (reread
  data with a `z0` field had it subtracted), `--reference_DEM_file` (`z_ref`;
  its `--reference_DEM_uncertainty` constraint on z0 is kept), and
  `assign_sigma_corr`'s slope term (data with `time_corr`).
- `--slope_bias_from_z0 N` (1 <= N < `--max_iterations`): N iterations without,
  then the rest with, per-bias_ID horizontal offsets scaled by the slopes of the
  first pass's surface (z0 + dz + fine grids + `--reference_DEM_file` /
  `lagrangian_ref_dem`; `slope_bias.py`).  The second pass continues the first's
  iteration count and edits; errors only after it.  With slope biases (also
  `--DEM_slope_bias_scale`) the biases' expected size is `sigma_corr_base`
  (sigma_corr without slope x geolocation-error terms; `use_sigma_corr_base`).
  Rereads use the stored `z_x/z_y/E_scale_*` fields, checked against the
  record in `/meta/slope_bias` (source fit/DEM, E_geo, E_rate, slope terms;
  `slope_bias.check_slope_bias_fields`): another source is an error, other
  expected offsets are reported (`--slope_bias_recompute_E` recomputes them).
- `--read_DEM_shift_estimates`: use each DEM's `_shift_est.h5` registration
  (skip DEMs failing `apply_DEM_metadata`'s tests, apply shift and tilt).  Off
  by default since Nov 2026; the files are otherwise ignored.
- `--DEM_dt_min` and `--bias_nsigma_edit` take `None` (`none_or`): a
  `--X=None` after the `@` files undoes the value they set.
  `--bias_nsigma_edit=0` does not turn bias editing off; it edits every bias.
- `--DEM_bias_tables` (opt-in, never a default): subtract each DEM's
  fit_DEM_bias bias (plane + jitter + stripe, not dh/dt) from its data when
  read (`read_DEM_data.apply_DEM_bias_models`, before decimation; DEMs
  without a model are left as they are), from the models tables
  (`DEM_bias_tables.DEMBiasModels`, rows overlapping the tile).  The fit
  still fits its own DEM biases.  `/data` keeps the correction
  (`DEM_bias_corr`); rereads do not reapply it.
- `--lagrangian` and `--lagrangian_dz_spacing`: switch on Lagrangian
  (moving-reference-frame) fitting, handled via `lagrangian_functions.py`.
- Mask roles: the mask built from `--mask_file`/`--tide_mask_keep_val`/
  `--and_mask_files`/`--or_mask_files` is named `default`.  `--masks NAME:FILE`
  adds named masks; `--grid_masks z0:NAME dz:NAME` and `--data_mask NAME` assign
  them to the model grids and to data selection (unassigned roles use
  `default`; with no roles assigned, the legacy single-mask code path runs
  unchanged).  In full-Lagrangian fits the data mask is evaluated at the
  measurement (pre-advection) locations, the grid masks at Lagrangian
  coordinates.  Role resolution lives in `LSsurf.grid_functions.resolve_mask_roles`.
  `--lagrangian_grid_masks` (= `--grid_masks z0:advected_any dz:advected`) builds
  the grid masks by advecting the model nodes and sampling the data mask
  (`lagrangian_functions.advect_mask`): z0 covers parcels inside the data mask
  at any time in the fit, dz gets a time-varying mask (LSsurf writes `dz/mask`
  3-D whenever the dz grid has a time-varying mask).  pointCollection writes
  boolean grid fields (the masks) as uint8 with a nodata value of 255; they read
  back as float.
- Output is an HDF5 file (`E<x_km>_N<y_km>.h5`) with groups `/data`, `/meta`,
  `/RMS`, `/E_RMS`, `/bias`, `/grid_bias`, `/jitter_bias`, plus model fields
  (`z0`, `dz`, `lagrangian_dz`, ...) written via `pc.grid.data.to_h5`.
  `/data` (most of the file) is written with `pc.data.to_h5`: gzip, with
  shuffle where pointCollection supports it (uncompressed before
  2026-12-29, 5-6x larger).

### Tiled / parallel production runs

These scripts generate large queues of `fit_altimetry.py` commands intended to be
run with `xargs` or with the `parallel_boss`/`pboss` job runner (a sibling repo,
referenced via `--pboss` flags):
- `scripts/make_OIB_queue.py` — generates `prelim`/`matched` command lists for a
  region, given a `default_args` file and optional region bounds file.
- `scripts/make_mos_tiles.py` — splits a region into 200 km output tiles and
  generates per-tile `make_mosaic.py` queues (`--prelim`/`--matched`, `--pboss`;
  `--calc_sigma` adds the sigma fields, `--calc_lags` the dzdt lag groups
  without sigma).  `scripts/make_mos_tiles_nc.py` writes ATL15-style netCDF tiles
  instead; `scripts/make_tile_tifs.py` / `make_mosaic_tifs.py` make GeoTIFFs.
- `make_tiles.sh`, `run_AA_tiles.sh` — old shell drivers; they call the retired
  `make_200km_tiles.py`.
- Retired scripts are kept in `scripts/old/` (e.g. `make_200km_tiles.py`,
  replaced by `make_mos_tiles.py`; `make_SMB_for_z0.py`, replaced by
  `make_dem_for_time.py`), with no entry points.

The `par_run*/`, `tile_run_*/`, `queues/`, `AA_OIB_runs/` directories are
working/scratch directories from production runs (queue files, logs,
comms/done/running state for the parallel job runner) — not source code.

## Architecture

### Fit pipeline (`altimetryFit/fit_altimetry.py`)

`fit_altimetry()` is the central function; `main()`/`parse_inputs()` wrap it as a CLI.
Rough flow for a tile centered at `xy0` with width `Width`:

1. **Mask setup** — load `mask_file` (or build a default all-ones mask), apply
   `and_mask_files`/`or_mask_files`, tide-mask "keep" regions, and grounding-zone
   relaxation (`mask_functions.py`).
2. **Lagrangian setup** (optional) — `lagrangian_functions.setup_lagrangian()`
   computes advected bounds/coordinates using `pointAdvection` velocity grids.
3. **Data loading** — one of:
   - `read_optical.read_optical_data()`: queries `geoIndex` files for laser
     altimetry (ICESat/ICESat-2/ATM/LVIS, via `read_ICESat2.py`) and DEMs (via
     `read_DEM_data.py`, including PGC DEM jitter/stripe bias models from
     `bias_functions/DEM_jitter_fit.py` and `get_ATC_xform.py`).
     `read_ICESat2` reads only the ATL06 fields its edits need plus those of its
     `fields` argument (extra fields to return; None = `spot` and the azimuth /
     coelevation fields that `read_optical`'s geolocation-bias correction uses;
     `fit_DEM_bias` asks for none).  It sorts the segments by track (one beam
     of one rgt in one cycle) and edits, blockmedians and sets `sigma_corr` on
     whole arrays, returning a list of one `pc.data` (one object per track
     before 2026-12-18; same values, but in a blockmedian bin with equal
     heights it now takes the earliest segment, where the old sort's choice
     was arbitrary).
   - `read_CS2_data.read_CS2_data()`: CryoSat-2 POCA/swath data (radar_key sensors),
     from CS2_proc geoIndex tiles (GI_files keys `POCA`, `swath`) and/or a CS2_proc
     GeoParquet archive (`"CS2_archive": {"root": ..., "region": "AA"|"Arctic"}`, read
     with altimetryData's `read_box`).  `--param_files CS2:file` is optional; its
     `bias_lookup_dir` power x slope tables are chosen by hemisphere (`CS_AA_*`,
     `CS_GL_*`; a missing table is an error) unless `POCA_correction_file` /
     `swath_correction_file` name them.  Known bad orbits
     (`package_data/CS2_known_bad_orbits.json`) are removed only from data with an
     `abs_orbit` field (CS2_proc output since 12/2026).
   - `reread_data_from_fits.reread_data_from_fits()`: reloads `/data` from
     previously written tile `.h5` files (used for `--matched` / re-fits).
   - Each source assigns a numeric `sensor` code (see `sensors.py`; positive =
     laser altimeters, negative = CryoSat-2, other values = DEM sensors keyed by
     filename).  DEM data get their full acquisition time from the PGC metadata
     (`read_DEM_data.DEM_acquisition_time`; downloaded via `get_pgc` if missing).
4. **Corrections** — tide correction (`apply_tides.py`, via `pyTMD`), firn/SMB
   correction (`SMB_corr_from_grid.py` for MERRA2-hybrid grids, or
   `SMBcorr.assign_firn_variable` for other models), reference-DEM subtraction.
5. **Bias model construction** — `sensor_grid_bias_params` describes per-sensor
   spatial bias grids (e.g. DEM jitter/along-track-stripe bias from
   `bias_functions/DEM_jitter_fit.py`, or Lagrangian `dz` from
   `lagrangian_functions.setup_lagrangian_fit`/`parse_lagrangian_fit`).
6. **Fit** — calls `LSsurf.smooth_fit.smooth_fit()` with the assembled data, masks,
   constraint-scaling maps, error budgets (`E_RMS`), and bias params.
7. **Output** — `save_fit_to_file()` / `save_errors_to_file()` write the result
   dict `S` (data, model fields `m`, errors `E`, RMS stats, input args) to HDF5.

### `surfaceModel` (`altimetryFit/surfaceModel.py`)

A `pc.grid.data` subclass for evaluating a saved fit (or mosaic of tiles) at
arbitrary x/y/t. Loads `z0`/`dz`/`lagrangian_dz` groups from a tile file
(`from_tile`), a directory of per-component files (`from_h5_directory`), or
mosaicked tiles (`from_mosaic_tiles`). `get_z()` combines `z0 + dz (+
lagrangian_dz)`; for Lagrangian/shelf regions, points are advected through a
`pointAdvection`-derived `xy0`/`xy1` velocity interpolator before interpolation.
`get_z_ice()`/`get_z_surf()` apply firn-air-content (FAC) and SMB corrections from a
MERRA2-hybrid grid (`SMB_file`) to convert ice-equivalent surface elevation to
ice/snow surface elevation. `eval_model.py` provides higher-level helpers built on
`surfaceModel` for evaluating saved bias models.

### DEM bias / jitter pipeline

PGC (Polar Geospatial Center) strip DEMs have along-track "jitter" and
cross-track "stripe" artifacts that are fit as additional bias-grid parameters
during the surface fit:
- `get_ATC_xform.py` computes the along-track-coordinate transform (origin +
  basis vectors) for a DEM strip from its footprint polygon.
- `bias_functions/DEM_jitter_fit.py` provides the `setup_function`/
  `parsing_function` pair (referenced by name from
  `default_args/DEM_jitter_bias_params*.txt` via `--DEM_grid_bias_params_file`)
  that LSsurf uses to set up and parse these per-DEM bias grids.
- `read_DEM_data.read_DEM_biases()` / `eval_DEM_biases()` reload these bias models
  from a saved fit file and evaluate them for arbitrary data points.
- `est_DEM_jitter_AT.py` / `est_DEM_biases.py` are standalone driver scripts for
  estimating these biases.
- `fit_DEM_bias.py` fits each strip's jitter, stripe, plane and per-20-km
  dh/dt directly against ICESat-2 (with `--out_dir`, a group of strips from
  one read, written as Parquet tables: `DEM_bias_tables.py`).  Its biases
  use altimetryFit's sign (DEM = surface + bias); its outputs before
  2026-12-17 held the opposite sign (ICESat-2 - DEM), and newer ones record
  the convention (`DEM_bias_tables.SIGN_CONVENTION`).  Floating points
  (by the class mask) beyond the `--tide_adjustment_file` grid's extent get
  the model tide without the flexure adjustment (the Antarctic grid stops
  short of South Georgia and the South Sandwich Islands, where BedMachine
  has some floating pixels; `apply_tides` cannot read a grid with no nodes
  in its bounds).
  `scripts/make_DEM_bias_queue.py` groups an inventory's strips (100-km
  tile x 1-yr bin) into fit_DEM_bias commands; `--max_segments` (with
  `--cell_counts`, the ATL06T version's level-10 S2 cell counts) caps a
  group's predicted ICESat-2 segments, an upper bound (reads held 0.3-0.8
  of it), since a job's memory is about 0.3 GB per million segments read.
  `DEM_bias_tables.py merge RUN_DIR --region R` (`merge_run`) merges a
  run's finished jobs into `RUN_DIR/R_models.parquet` and
  `R_blocks.parquet`: same schemas, sorted along a Hilbert curve of each
  row's bounds center in small row groups, so `--DEM_bias_tables` and
  `--DEM_block_stats_files` can take the one file per region; a key in two
  jobs is an error.
- `register_DEMs/` contains scripts for registering WorldView DEM strips against
  ICESat-2/CryoSat-2 (independent of the main fit pipeline).
- `pgc_2m_dem.py` is a `pc.grid.data` subclass that also loads the PGC `_matchtag`
  raster alongside a DEM.

### Lagrangian fitting (`lagrangian_functions.py`)

For ice shelves / fast-moving ice, points can be fit in a Lagrangian (advected)
reference frame rather than a fixed grid:
- `setup_lagrangian()` reads velocity grids (`pointAdvection`, `xy01_grids` format)
  and computes advected domain bounds for a given `lagrangian_epoch`.
- `update_data_for_lagrangian()` / `update_output_data_for_lagrangian()` move data
  points to/from the advected frame before/after fitting.
- When `lagrangian_dz_spacing` is set, a separate `lagrangian_dz` grid (fixed in
  the advected frame) is fit as a `sensor_grid_bias_params` entry via
  `setup_lagrangian_fit`/`parse_lagrangian_fit`.
- In full-Lagrangian fits the data are read for the area the tile's parcels
  cover during the fit (`setup_lagrangian` bounds), but selected and decimated
  in the fit's frame: `fit_altimetry` passes a `lagrangianFrame` (advection
  grid, tile, data mask) to `read_optical_data`, and the decimating readers
  (`read_ICESat2`, `read_DEM_data`, `read_ATM`, `read_LVIS`) keep only the data
  that `update_data_for_lagrangian` will keep, compute their blockmedian scales
  from those (so `N_target_*` are counts in the tile), and evaluate the
  no-decimation mask at the epoch positions (a mask in Lagrangian
  coordinates).  `--decimate_before_advection` restores the old behaviour
  (scales over the whole read area, mask at the measurement positions).
  The readers interpolate the epoch positions once per raw datum
  (`lagrangianFrame.select_data`/`assign_epoch_xy`: fields `x_epoch`,
  `y_epoch`); the blockmedians (`decimation_mask.blockmedian`) keep them for
  picked points and set NaN for averaged values, which
  `lagrangianFrame.complete_epoch_xy` interpolates (with data from readers
  without the frame, e.g. CS2).  The no-decimation mask, `fit_altimetry`'s
  `no_decimation` flag and `update_data_for_lagrangian` use them (it drops
  them).
- `lagrangian_functions_original.py` is a pre-refactor copy kept for reference.

### Sensor numbering convention

Sensor codes used throughout (`data.sensor`) are defined in `altimetryFit/sensors.py`
(`laser_key()`: `ICESat1=1, ICESat2=2, ATM=3, ATM_ICESSN=3.5, LVIS=4, riegl=5`;
`radar_key()`: `CS2_POCA=-2, CS2_swath=-1`; `read_optical.laser_key` and
`read_CS2_data.radar_key` re-export them), together with per-sensor platform
(orbital/airborne) and the geolocation errors used for slope biases.  The
configuration can be replaced from a json file (`--sensor_config_file`, or the
`ALTIMETRYFIT_SENSOR_CONFIG` environment variable; template
`default_args/sensor_config.json`).  DEMs are numbered from one more than the
largest altimeter number, keyed by filename in `sensor_dict`.  Fit files record
number -> name in `/meta/sensors` (`sensor_attr_name`: `sensor_3.5`,
`sensor_-2`; files before Nov 2026 wrote 3.5 as `sensor_3`), and code
classifies sensors by name (`sensors.classify_sensors(sensor_dict)`), not by
number ranges.
