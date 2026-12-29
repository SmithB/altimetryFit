#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tables of DEM bias fits (fit_DEM_bias.fit_DEMs results).

A run of fit_DEM_bias over many DEMs writes, for each job (a group of DEMs
fit from one ICESat-2 read), under its out_dir:

    models/<group>.parquet   one row per DEM of the group, whatever its status
    blocks/<group>.parquet   one row per fitted DEM and block (block_size
                             squares, edges on multiples of block_size) holding
                             ICESat-2 data of its fit
    points/<group>.parquet   (optional) the ICESat-2 data of each fit, with
                             their residuals and model parts

Each file is written under a temporary name and renamed; the models file is
written last, so a job is done when its models and blocks files exist.  The
models and blocks files are GeoParquet (polygons in the polar stereographic
projection of the hemisphere: EPSG 3413 or 3031), with fixed schemas
(MODEL_SCHEMA, BLOCK_SCHEMA) so the files of every job can be merged.

merge_run (DEM_bias_tables.py merge run_dir --region R) merges a run's
finished jobs into <region>_models.parquet and <region>_blocks.parquet
(merged_files), with the same schemas, sorted spatially (spatial_index) in
row groups that cover small areas, so reads limited to a tile's bounds
(read_models, DEMBiasModels) skip most of the file.  (DEMBlockScreen reads
its columns of the whole file, then selects the tile's blocks: about 0.4 s
for the AA blocks file.)

Sign (SIGN_CONVENTION): the bias (jitter, stripe, plane) is DEM - surface,
altimetryFit's convention (fit_altimetry's jitter_bias: DEM = surface +
bias), so the corrected DEM is DEM - bias.  The fit estimates it from
ICESat-2: z_IS2 - z_DEM = dh_dt*(t - t_DEM) - bias.  fit_DEM_bias's outputs
before 2026-12-17 (per-DEM h5 and json files) held the opposite sign
(ICESat-2 - DEM); every table records the convention in its metadata
(key 'fit_DEM_bias', 'sign_convention').  dh/dt is the surface's rate of
elevation change (m/yr), not a bias.

Models table (MODEL_SCHEMA): a DEM strip is identified by key, its 2-m name
(read_DEM_data.get_2m_filename), so all resolutions and copies of a strip
find its row.
    key, DEM (the file that was fit), group, status ('fit', 'floating_only',
        'no_data', 'no_residuals', 'too_few_data', 'error'), message
    t_DEM, t_source : the DEM's time (decimal year) and its source ('meta'
        for the PGC metadata, 'filename' for the date in the file name)
    f_grounded, f_floating, f_ocean : fractions of the DEM's valid pixels
    xform_origin [x, y], xform_basis_vectors [b00, b01, b10, b11] : the
        along-track transform: (x_atc, y_atc) = ([x, y] - origin) @ basis
    plane_x_slope, plane_y_slope (m/km), plane_offset (m), plane_x0,
        plane_y0 (m) : the plane fit, plane_offset + (plane_x_slope*(x -
        plane_x0) + plane_y_slope*(y - plane_y0))/1000; its origin is the
        along-track transform's
    jitter_x0, jitter_dx, jitter_z : the jitter grid: values (float32) at
        x_atc = jitter_x0 + k*jitter_dx, linearly interpolated
    stripe_y0, stripe_dy, stripe_z : the stripe grid, along y_atc
    The bias is plane + jitter + stripe (eval_bias).
    dh_dt_block_size (m), dh_dt_xmin, dh_dt_ymin, dh_dt (m/yr), dh_dt_N,
        dh_dt_t_span (yr) : the dh/dt fit: lists with one value per rate
        block (the blocks [xmin, xmin + size) x [ymin, ymin + size) with
        enough data), its rate, its number of data, and their time span;
        the fit's surface change at time t is dh_dt*(t - t_DEM) (eval_dh_dt)
    fit statistics: N_points (ICESat-2 points on valid DEM data), N_data
        (points kept by the three-sigma edit), N_floating, n_iterations,
        R0 and R (RDE of the kept residuals before and after the fit),
        std_r0, std_r, sigma_extra, sigma_extra_floating, jitter_rms,
        stripe_rms, n_rate_blocks, f_after_DEM (fraction of the data after
        t_DEM), dt_min, dt_max (data time - t_DEM, yr)
    timing: fit_seconds (this DEM), group_read_seconds (the group's
        ICESat-2 read), group_size
    provenance: ATL06T_root, ATL06T_version, altimetryFit_commit,
        fit_params (JSON)
    xmin, ymin, xmax, ymax : bounds of the outline (for selecting the DEMs
        in an area without reading the geometries; see read_models)
    geometry : outline of the DEM's valid data (1-km blocks)

Blocks table (BLOCK_SCHEMA): the columns of DEM_block_stats that
DEMBlockScreen reads (DEM, xmin, ymin, xmax, ymax, N_points,
N_points_edited, RDE), so the screen can read it, and:
    key, t_DEM, group
    N_points : the block's ICESat-2 points in the fit
    N_points_edited : of these, the points removed by the three-sigma edit
    RDE : RDE of the residuals after the fit, all N_points
    RDE_kept, r_median : RDE and median of the kept residuals
    The residuals are r = z_IS2 - (z_DEM - bias) - dh_dt*(t - t_DEM).
    RDE_0 : RDE from DEM_block_stats.block_fit of the residuals before the
        fit (z_IS2 - z_DEM, with an offset and a rate in the block only)
    dh_dt : the block's rate from the fit (NaN if the block has none)
    bias_mean, bias_std : mean and standard deviation of the bias (plane +
        jitter + stripe, DEM - surface) at the block's points
    f_floating : fraction of the block's points on floating ice
    t_span : time span of the block's points (yr)
    geometry : the block's square
"""
import os
import json
import subprocess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

EPSG = {1: 3413, -1: 3031}
STATUS_FIT = 'fit'
SIGN_CONVENTION = ('bias (jitter, stripe, plane) = DEM - surface, as fit_altimetry\'s jitter_bias (DEM = surface + '
                   'bias; corrected DEM = DEM - bias); flipped on 2026-12-17: fit_DEM_bias outputs before then held '
                   'ICESat-2 - DEM.  dh_dt: surface elevation change rate (m/yr), unchanged')
GRID_NAMES = {'jitter': 'sensor_0_jitter_x_atc', 'stripe': 'sensor_0_stripe_y_atc'}
TABLES = ['models', 'blocks', 'points']

_f64, _f32, _i64, _str = pa.float64(), pa.float32(), pa.int64(), pa.string()

STAT_COLUMNS = [('N_points', _i64), ('N_data', _i64), ('N_floating', _i64), ('n_iterations', _i64),
                ('R0', _f64), ('R', _f64), ('std_r0', _f64), ('std_r', _f64), ('sigma_extra', _f64),
                ('sigma_extra_floating', _f64), ('jitter_rms', _f64), ('stripe_rms', _f64),
                ('n_rate_blocks', _i64), ('f_after_DEM', _f64), ('dt_min', _f64), ('dt_max', _f64),
                ('fit_seconds', _f64)]

MODEL_SCHEMA = pa.schema(
    [('key', _str), ('DEM', _str), ('group', _str), ('status', _str), ('message', _str),
     ('t_DEM', _f64), ('t_source', _str), ('f_grounded', _f64), ('f_floating', _f64), ('f_ocean', _f64),
     ('xform_origin', pa.list_(_f64)), ('xform_basis_vectors', pa.list_(_f64)),
     ('plane_x_slope', _f64), ('plane_y_slope', _f64), ('plane_offset', _f64), ('plane_x0', _f64),
     ('plane_y0', _f64),
     ('jitter_x0', _f64), ('jitter_dx', _f64), ('jitter_z', pa.list_(_f32)),
     ('stripe_y0', _f64), ('stripe_dy', _f64), ('stripe_z', pa.list_(_f32)),
     ('dh_dt_block_size', _f64), ('dh_dt_xmin', pa.list_(_f64)), ('dh_dt_ymin', pa.list_(_f64)),
     ('dh_dt', pa.list_(_f64)), ('dh_dt_N', pa.list_(_i64)), ('dh_dt_t_span', pa.list_(_f64))]
    + STAT_COLUMNS
    + [('group_read_seconds', _f64), ('group_size', _i64),
       ('ATL06T_root', _str), ('ATL06T_version', _str), ('altimetryFit_commit', _str), ('fit_params', _str),
       ('xmin', _f64), ('ymin', _f64), ('xmax', _f64), ('ymax', _f64), ('geometry', pa.binary())])

BLOCK_SCHEMA = pa.schema(
    [('key', _str), ('DEM', _str), ('group', _str), ('t_DEM', _f64),
     ('xmin', _f64), ('ymin', _f64), ('xmax', _f64), ('ymax', _f64),
     ('N_points', _i64), ('N_points_edited', _i64), ('RDE', _f64), ('RDE_kept', _f64), ('r_median', _f64),
     ('RDE_0', _f64), ('dh_dt', _f64), ('bias_mean', _f64), ('bias_std', _f64), ('f_floating', _f64),
     ('t_span', _f64), ('geometry', pa.binary())])

# point fields kept in double precision; the others are written as float32
POINT_F64 = ['x', 'y', 'time']


def code_version():
    """the altimetryFit git commit (with '-dirty' if tracked files are modified), or None"""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        commit = subprocess.run(['git', '-C', repo, 'rev-parse', '--short=12', 'HEAD'], capture_output=True,
                                text=True, timeout=30).stdout.strip()
        if not commit:
            return None
        dirty = subprocess.run(['git', '-C', repo, 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, timeout=30).stdout.strip()
        return commit + ('-dirty' if dirty else '')
    except Exception:
        return None


def job_files(out_dir, group):
    """the files of a job: {table: path}"""
    return {table: os.path.join(out_dir, table, group + '.parquet') for table in TABLES}


def job_done(out_dir, group):
    """whether a job's models and blocks files exist"""
    files = job_files(out_dir, group)
    return os.path.isfile(files['models']) and os.path.isfile(files['blocks'])


def _finite(val):
    if val is None:
        return None
    val = float(val)
    return val if np.isfinite(val) else None


def model_row(result, run=None, rate_block_size=2.e4):
    """
    The models-table row (a dict) of a fit_DEMs result.  run: dict of the
    columns that are the same for the whole job (group, provenance).
    rate_block_size: the fit's dh/dt block size.
    """
    row = {'key': result.get('key'), 'DEM': result.get('DEM_file'), 'status': result.get('status'),
           'message': result.get('message'), 't_DEM': result.get('DEM_time'), 't_source': result.get('t_source')}
    row.update(run or {})
    for key, val in (result.get('fractions') or {}).items():
        row['f_' + key] = val
    xform = result.get('xform')
    if xform is not None:
        row['xform_origin'] = np.asarray(xform['origin'], dtype=float).ravel().tolist()
        row['xform_basis_vectors'] = np.asarray(xform['basis_vectors'], dtype=float).ravel().tolist()
    plane = result.get('plane')
    if plane is not None:
        row.update({'plane_' + key: val for key, val in plane.items()})
        row['plane_x0'], row['plane_y0'] = row['xform_origin']
    grids = result.get('bias_grids') or {}
    for name, coord in [('jitter', 'x'), ('stripe', 'y')]:
        grid = grids.get(GRID_NAMES[name])
        if grid is None:
            continue
        x = np.asarray(grid.x, dtype=float)
        row[f'{name}_{coord}0'] = x[0]
        row[f'{name}_d{coord}'] = x[1] - x[0] if x.size > 1 else np.nan
        row[f'{name}_z'] = np.asarray(grid.z, dtype=np.float32).ravel()
    if result.get('status') == 'fit':
        rates = result.get('rates') or []
        row['dh_dt_block_size'] = rate_block_size
        row['dh_dt_xmin'] = [r['bx']*rate_block_size for r in rates]
        row['dh_dt_ymin'] = [r['by']*rate_block_size for r in rates]
        for key in ['dh_dt', 'N', 't_span']:
            row['dh_dt' if key == 'dh_dt' else 'dh_dt_' + key] = [r[key] for r in rates]
    stats = dict(result.get('stats') or {})
    row.update({key: stats.get(key) for key, _ in STAT_COLUMNS})
    for key in ['group_read_seconds', 'group_size']:
        if key in result:
            row[key] = result[key]
    outline = result.get('outline')
    row['geometry'] = outline.wkb if outline is not None else None
    if outline is not None:
        row['xmin'], row['ymin'], row['xmax'], row['ymax'] = outline.bounds
    return row


def eval_bias(row, x, y):
    """
    The bias (plane + jitter + stripe; DEM - surface, see SIGN_CONVENTION:
    subtract it from the DEM) of a models-table row (a dict or a pandas
    row) at points x, y.  NaN if the row has no model.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if row['status'] != 'fit':
        return np.full(x.shape, np.nan)
    origin = np.asarray(row['xform_origin'], dtype=float)
    basis = np.asarray(row['xform_basis_vectors'], dtype=float).reshape(2, 2)
    dx, dy = x - origin[0], y - origin[1]
    atc = np.c_[dx.ravel(), dy.ravel()] @ basis
    out = (row['plane_x_slope']*(x - row['plane_x0']) + row['plane_y_slope']*(y - row['plane_y0']))/1000. \
        + row['plane_offset']
    for name, coord, col in [('jitter', 'x', 0), ('stripe', 'y', 1)]:
        z = np.asarray(row[f'{name}_z'], dtype=float)
        nodes = row[f'{name}_{coord}0'] + np.arange(z.size)*row[f'{name}_d{coord}']
        out = out + np.interp(atc[:, col], nodes, z).reshape(x.shape)
    return out


def eval_dh_dt(row, x, y):
    """
    The fitted dh/dt (m/yr) of a models-table row at points x, y: the rate
    of the rate block holding each point, NaN outside the rate blocks (and
    if the row has no fit).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    out = np.full(x.shape, np.nan)
    if row['status'] != 'fit' or len(row['dh_dt']) == 0:
        return out
    size = row['dh_dt_block_size']
    bx, by = np.floor(x/size).astype(int), np.floor(y/size).astype(int)
    for x0, y0, rate in zip(row['dh_dt_xmin'], row['dh_dt_ymin'], row['dh_dt']):
        out[(bx == int(np.round(x0/size))) & (by == int(np.round(y0/size)))] = rate
    return out


def block_rows(result, block_size=2.e4, group=None):
    """
    The blocks-table rows (a list of dicts) of a fit_DEMs result with
    status 'fit' (its data are needed).
    """
    from altimetryFit.DEM_block_stats import block_fit, RDE
    D = result['data']
    t_DEM = result['DEM_time']
    bx = np.floor(D.x/block_size).astype(int)
    by = np.floor(D.y/block_size).astype(int)
    rates = {(r['bx'], r['by']): r['dh_dt'] for r in result.get('rates') or []}
    bias = D.bias_plane + D.bias_jitter + D.bias_stripe
    valid = D.valid > 0
    rows = []
    order = np.lexsort((bx, by))
    keys = np.c_[bx[order], by[order]]
    breaks = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1
    for ii in np.split(order, breaks):
        if ii.size == 0:
            continue
        ix, iy = int(bx[ii[0]]), int(by[ii[0]])
        v = valid[ii]
        r = D.r[ii]
        rows.append({'key': result['key'], 'DEM': result['DEM_file'], 'group': group, 't_DEM': t_DEM,
                     'xmin': ix*block_size, 'ymin': iy*block_size,
                     'xmax': (ix + 1)*block_size, 'ymax': (iy + 1)*block_size,
                     'N_points': int(ii.size), 'N_points_edited': int(ii.size - v.sum()),
                     'RDE': RDE(r), 'RDE_kept': RDE(r[v]),
                     'r_median': float(np.median(r[v])) if np.any(v) else np.nan,
                     'RDE_0': block_fit(D.r0[ii], D.time[ii], t_DEM)['RDE_0'],
                     'dh_dt': rates.get((ix, iy), np.nan),
                     'bias_mean': float(np.mean(bias[ii])), 'bias_std': float(np.std(bias[ii])),
                     'f_floating': float(np.mean(D.floating[ii] > 0)), 't_span': float(np.ptp(D.time[ii]))})
    if len(rows) > 0:
        import shapely
        boxes = shapely.box(*[np.array([row[key] for row in rows]) for key in ['xmin', 'ymin', 'xmax', 'ymax']])
        for row, wkb in zip(rows, shapely.to_wkb(boxes)):
            row['geometry'] = wkb
    return rows


def strip_key(DEM_file):
    """the key of a DEM file: its 2-m name (read_DEM_data.get_2m_filename), or its name if it has none"""
    from altimetryFit.read_DEM_data import get_2m_filename
    try:
        return get_2m_filename(DEM_file)
    except AttributeError:
        return os.path.basename(DEM_file)


def _expand(files):
    import glob
    if isinstance(files, str):
        files = files.split(',')
    out = []
    for pattern in files:
        out += sorted(glob.glob(pattern)) if any(c in pattern for c in '*?[') else [pattern]
    return out


def read_models(files, keys=None, bounds=None, status=STATUS_FIT, columns=None, geo=False):
    """
    Read rows of models tables.

    files : a file, a glob pattern, a comma-separated list of them, or a
        list (per-job files or merged ones)
    keys : DEM keys (2-m names) or DEM files of any resolution: only their
        rows are read
    bounds : [[xmin, xmax], [ymin, ymax]]: only the DEMs whose outline's
        bounds overlap it are read
    status : only rows with this status ('fit' by default; None: all)
    columns : the columns to read (default all)
    geo : return a geopandas GeoDataFrame (the geometry column is needed)

    A key listed in more than one file (a group fit twice) keeps its last
    row.  Returns a pandas DataFrame (geometry as WKB) or a GeoDataFrame.
    """
    import pyarrow.dataset as ds
    paths = _expand(files)
    if len(paths) == 0:
        raise FileNotFoundError(f'read_models: no files match {files}')
    filt = None

    def _and(a, b):
        return b if a is None else a & b
    if keys is not None:
        filt = _and(filt, ds.field('key').isin(sorted({strip_key(key) for key in keys})))
    if bounds is not None:
        (x0, x1), (y0, y1) = bounds
        filt = _and(filt, (ds.field('xmax') > x0) & (ds.field('xmin') < x1)
                    & (ds.field('ymax') > y0) & (ds.field('ymin') < y1))
    if status is not None:
        filt = _and(filt, ds.field('status') == status)
    if columns is not None and 'key' not in columns:
        columns = ['key'] + list(columns)
    table = ds.dataset(paths, format='parquet', schema=MODEL_SCHEMA).to_table(filter=filt, columns=columns)
    df = table.to_pandas().drop_duplicates(subset='key', keep='last').reset_index(drop=True)
    if geo:
        import geopandas as gpd
        import shapely
        geo_meta = json.loads(pq.read_schema(paths[0]).metadata[b'geo'])
        crs = geo_meta['columns']['geometry']['crs']
        df = gpd.GeoDataFrame(df.drop(columns='geometry'), geometry=shapely.from_wkb(df['geometry'].values),
                              crs=json.dumps(crs))
    return df


class DEMBiasModels:
    """
    The bias models of DEMs, from models tables (see read_models for files,
    bounds, and keys): look up the model of a DEM file of any resolution or
    copy, and evaluate its bias (DEM - surface) or dh/dt.
    """
    def __init__(self, files, bounds=None, keys=None):
        self.models = read_models(files, keys=keys, bounds=bounds).set_index('key', drop=False)

    def row(self, DEM_file):
        """the models row of a DEM file's strip, or None"""
        key = strip_key(DEM_file)
        return self.models.loc[key] if key in self.models.index else None

    def bias(self, DEM_file, x, y):
        """the bias (DEM - surface: subtract it from the DEM) at x, y; NaN for a DEM without a model"""
        row = self.row(DEM_file)
        return np.full(np.shape(x), np.nan) if row is None else eval_bias(row, x, y)

    def dh_dt(self, DEM_file, x, y):
        """the fitted dh/dt (m/yr) at x, y; NaN outside the rate blocks and for a DEM without a model"""
        row = self.row(DEM_file)
        return np.full(np.shape(x), np.nan) if row is None else eval_dh_dt(row, x, y)


def export_h5(row, out_file):
    """
    Write a models-table row (status 'fit') to out_file, with
    fit_DEM_bias.write_output: the h5 file of jitter and stripe grids that
    eval_model.read_DEM_biases reads (DEM - surface, altimetryFit's sign),
    and a companion .json file with the plane, its origin, the dh/dt
    blocks, the fit's statistics, and its provenance.  Grid values are the
    table's (float32).
    """
    import pointCollection as pc
    from altimetryFit.fit_DEM_bias import write_output
    if row['status'] != STATUS_FIT:
        raise ValueError(f"export_h5: {row['key']} has status {row['status']}: no model")
    xform = {'origin': np.asarray(row['xform_origin'], dtype=float),
             'basis_vectors': np.asarray(row['xform_basis_vectors'], dtype=float).reshape(2, 2)}
    grids = {}
    for name, coord in [('jitter', 'x'), ('stripe', 'y')]:
        z = np.asarray(row[f'{name}_z'], dtype=float)
        grid = pc.grid.data().from_dict({'x': row[f'{name}_{coord}0'] + np.arange(z.size)*row[f'{name}_d{coord}'],
                                         'y': np.array([0.]), 'z': z})
        grid.xform = xform
        grids[GRID_NAMES[name]] = grid
    rates = [{'xmin': x0, 'ymin': y0, 'dh_dt': rate, 'N': N, 't_span': span}
             for x0, y0, rate, N, span in zip(row['dh_dt_xmin'], row['dh_dt_ymin'], row['dh_dt'], row['dh_dt_N'],
                                               row['dh_dt_t_span'])]
    summary = {'DEM_file': row['DEM'], 'key': row['key'], 'status': row['status'], 'DEM_time': row['t_DEM'],
               't_source': row['t_source'],
               'fractions': {key: row['f_' + key] for key in ['grounded', 'floating', 'ocean']},
               'plane': {key: row['plane_' + key] for key in ['x_slope', 'y_slope', 'offset', 'x0', 'y0']},
               'dh_dt_block_size': row['dh_dt_block_size'], 'rates': rates,
               'stats': {key: row[key] for key, _ in STAT_COLUMNS},
               'xform': xform,
               'ICESat2_source': {'root': row['ATL06T_root'], 'version': row['ATL06T_version']},
               'fit_params': json.loads(row['fit_params']) if row['fit_params'] else None,
               'group': row['group'], 'altimetryFit_commit': row['altimetryFit_commit'],
               'sign_convention': SIGN_CONVENTION, 'exported_from': 'models table'}
    write_output(out_file, row['DEM'], grids, summary)
    return out_file


def h5_name(key):
    """the default export file name of a DEM key: <key without .tif>_bias.h5"""
    return os.path.splitext(key)[0] + '_bias.h5'


def point_table(result):
    """the ICESat-2 data of a fit (a pyarrow table), with the DEM's key"""
    D = result['data']
    cols = {'key': pa.DictionaryArray.from_arrays(np.zeros(D.size, dtype=np.int32), [result['key']])}
    for field in D.fields:
        val = np.asarray(getattr(D, field))
        cols[field] = val.astype(float) if field in POINT_F64 else val.astype(np.float32)
    return pa.table(cols)


def _table(rows, schema):
    cols = {}
    for field in schema:
        vals = [row.get(field.name) for row in rows]
        if pa.types.is_floating(field.type):
            vals = [_finite(v) for v in vals]
        elif pa.types.is_integer(field.type):
            vals = [None if v is None else int(v) for v in vals]
        cols[field.name] = pa.array(vals, type=field.type)
    return pa.table(cols, schema=schema)


def geo_metadata(epsg, geometry_types):
    """GeoParquet metadata for a WKB 'geometry' column"""
    from pyproj import CRS
    return {'version': '1.0.0', 'primary_column': 'geometry',
            'columns': {'geometry': {'encoding': 'WKB', 'geometry_types': geometry_types,
                                     'crs': CRS.from_epsg(epsg).to_json_dict()}}}


def write_parquet(table, out_file, metadata=None, row_group_size=None):
    """
    write a pyarrow table under a temporary name, then rename it.  metadata: dict of JSON-able values;
    row_group_size: rows per row group (default pyarrow's)
    """
    if metadata is not None:
        meta = dict(table.schema.metadata or {})
        meta.update({key.encode(): json.dumps(val).encode() for key, val in metadata.items()})
        table = table.replace_schema_metadata(meta)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    tmp_file = os.path.join(os.path.dirname(os.path.abspath(out_file)),
                            f'.{os.path.basename(out_file)}.{os.getpid()}.tmp')
    try:
        pq.write_table(table, tmp_file, row_group_size=row_group_size)
        os.replace(tmp_file, out_file)
    finally:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)


def write_job(out_dir, group, model_rows, block_rows_, point_tables=None, hemisphere=1, run_info=None):
    """
    Write a job's tables: blocks (and points, if point_tables is not None)
    first, models last.  run_info: dict recorded in each file's metadata
    (key 'fit_DEM_bias').  Returns the files written.
    """
    files = job_files(out_dir, group)
    meta = {'fit_DEM_bias': run_info or {}}
    epsg = EPSG[hemisphere]
    write_parquet(_table(block_rows_, BLOCK_SCHEMA), files['blocks'],
                  metadata={**meta, 'geo': geo_metadata(epsg, ['Polygon'])})
    written = [files['blocks']]
    if point_tables is not None:
        if len(point_tables) > 0:
            points = pa.concat_tables(point_tables, promote_options='permissive')
        else:
            points = pa.table({'key': pa.array([], type=_str)})
        write_parquet(points, files['points'], metadata=meta)
        written.append(files['points'])
    write_parquet(_table(model_rows, MODEL_SCHEMA), files['models'],
                  metadata={**meta, 'geo': geo_metadata(epsg, ['Polygon', 'MultiPolygon'])})
    written.append(files['models'])
    return written


def hilbert_index(ix, iy, order=16):
    """
    The index along a Hilbert curve of the cells (ix, iy) of a 2**order by
    2**order grid (integers, 0 <= ix, iy < 2**order).  Consecutive indices
    are neighboring cells, so cells close together on the curve are close
    together in space.
    """
    x = np.array(ix, dtype=np.int64)
    y = np.array(iy, dtype=np.int64)
    n = np.int64(1) << order
    d = np.zeros(x.shape, dtype=np.int64)
    s = n >> 1
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s*s*((3*rx) ^ ry)
        # rotate the quadrant so the curve's sub-curves join up
        flip = (ry == 0) & (rx == 1)
        x[flip] = n - 1 - x[flip]
        y[flip] = n - 1 - y[flip]
        swap = ry == 0
        tmp = x[swap].copy()
        x[swap] = y[swap]
        y[swap] = tmp
        s >>= 1
    return d


def spatial_index(xmin, ymin, xmax, ymax, order=16):
    """
    The sort key of a spatially sorted table: the Hilbert index (on a
    2**order grid over the extent of all the rows) of the center of each
    row's bounds.  Rows without bounds get the largest int64, so they sort
    last.
    """
    xc = (np.asarray(xmin, dtype=float) + np.asarray(xmax, dtype=float))/2
    yc = (np.asarray(ymin, dtype=float) + np.asarray(ymax, dtype=float))/2
    good = np.isfinite(xc) & np.isfinite(yc)
    d = np.full(xc.shape, np.iinfo(np.int64).max, dtype=np.int64)
    if np.any(good):
        x0, y0 = xc[good].min(), yc[good].min()
        scale = max(xc[good].max() - x0, yc[good].max() - y0, 1.)
        n = 1 << order
        ix = np.clip(np.floor((xc[good] - x0)/scale*n), 0, n - 1).astype(np.int64)
        iy = np.clip(np.floor((yc[good] - y0)/scale*n), 0, n - 1).astype(np.int64)
        d[good] = hilbert_index(ix, iy, order=order)
    return d


def _spatial_sort(table):
    """table's rows sorted by spatial_index, then t_DEM, then key (and, for blocks, the block's corner)"""
    def col(name):
        return table[name].to_numpy(zero_copy_only=False)
    d = spatial_index(col('xmin'), col('ymin'), col('xmax'), col('ymax'))
    xmin, ymin = [np.nan_to_num(col(name), nan=np.inf) for name in ['xmin', 'ymin']]
    key = np.array(table['key'].to_pylist(), dtype=str)
    order = np.lexsort((xmin, ymin, key, np.nan_to_num(col('t_DEM'), nan=np.inf), d))
    return table.take(order)


MERGED_TABLES = {'models': MODEL_SCHEMA, 'blocks': BLOCK_SCHEMA}
MERGED_ROW_GROUP_SIZE = {'models': 2000, 'blocks': 20000}


def merged_files(out_dir, region):
    """the merged tables of a region: <out_dir>/<region>_models.parquet and <region>_blocks.parquet"""
    return {table: os.path.join(out_dir, f'{region}_{table}.parquet') for table in MERGED_TABLES}


def merge_run(run_dir, region, out_dir=None, overwrite=False, row_group_size=None, VERBOSE=False):
    """
    Merge a run's per-job models and blocks tables (run_dir/models/*.parquet,
    run_dir/blocks/*.parquet) into one file of each per region,
    <out_dir>/<region>_models.parquet and <region>_blocks.parquet (out_dir
    defaults to run_dir; merged_files), with the same schemas and GeoParquet
    metadata.

    Only finished jobs (both files) are merged; a job with a blocks file and
    no models file was interrupted and is reported and left out.  Groups
    listed in run_dir/groups.parquet (make_DEM_bias_queue's groups) without
    tables are reported and recorded.  A DEM key in more than one models
    file, or a block (key, xmin, ymin) in more than one blocks file, is an
    error.

    The rows are sorted spatially (spatial_index: the Hilbert index of the
    center of each row's bounds, then t_DEM and key; models rows without
    bounds, from DEMs with no outline, last) and written in row groups of
    row_group_size rows (dict by table, default MERGED_ROW_GROUP_SIZE), so
    the column statistics of each row group cover a small area and readers
    that filter on the bounds (read_models, DEMBiasModels) skip most row
    groups.

    The metadata (key 'fit_DEM_bias') keeps the run information that is the
    same in every job (sign_convention, fit_params, ...), with the values
    that differ between jobs other than the group under 'varying', and a
    'merged' record (source, date, code version, number of jobs and rows,
    groups without tables, sort order).

    Returns the dict of files written.
    """
    import datetime
    import glob
    import pyarrow.dataset as ds
    out_dir = run_dir if out_dir is None else out_dir
    out_files = merged_files(out_dir, region)
    if not overwrite:
        existing = [f for f in out_files.values() if os.path.exists(f)]
        if existing:
            raise FileExistsError(f'merge_run: {existing} exist (use overwrite)')
    sizes = dict(MERGED_ROW_GROUP_SIZE)
    if row_group_size is not None:
        sizes.update(row_group_size)
    groups = {table: {os.path.basename(f)[:-len('.parquet')]: f
                      for f in glob.glob(os.path.join(run_dir, table, '*.parquet'))} for table in MERGED_TABLES}
    unfinished = sorted(set(groups['blocks']) - set(groups['models']))
    no_blocks = sorted(set(groups['models']) - set(groups['blocks']))
    if no_blocks:
        raise ValueError(f'merge_run: {len(no_blocks)} groups have a models file and no blocks file, e.g. '
                         f'{no_blocks[:5]}')
    done = sorted(groups['models'])
    if len(done) == 0:
        raise FileNotFoundError(f'merge_run: no models tables in {run_dir}/models')
    if unfinished and VERBOSE:
        print(f'merge_run: left out {len(unfinished)} unfinished jobs (blocks file, no models file): {unfinished[:5]}')
    without_tables = []
    groups_file = os.path.join(run_dir, 'groups.parquet')
    if os.path.isfile(groups_file):
        import pandas as pd
        without_tables = sorted(set(pd.read_parquet(groups_file, columns=['group']).group) - set(done))
        if without_tables and VERBOSE:
            print(f'merge_run: {len(without_tables)} groups of {groups_file} have no tables: {without_tables[:5]}')

    out = {}
    for table_name, schema in MERGED_TABLES.items():
        files = [groups[table_name][group] for group in done]
        # the run information of every job: what is the same everywhere, and what differs (besides the group)
        infos, geo = [], None
        for f in files:
            meta = pq.read_schema(f).metadata or {}
            infos.append(json.loads(meta.get(b'fit_DEM_bias', b'{}')))
            this_geo = json.loads(meta[b'geo'])
            if geo is None:
                geo = this_geo
            elif this_geo['columns']['geometry']['crs'] != geo['columns']['geometry']['crs']:
                raise ValueError(f'merge_run: {f} has a different CRS from {files[0]}')
            else:
                types = set(geo['columns']['geometry']['geometry_types'])
                types |= set(this_geo['columns']['geometry']['geometry_types'])
                geo['columns']['geometry']['geometry_types'] = sorted(types)
        common, varying = {}, {}
        for key in sorted({key for info in infos for key in info} - {'group'}):
            vals = {json.dumps(info.get(key), sort_keys=True) for info in infos}
            if len(vals) == 1:
                common[key] = infos[0].get(key)
            else:
                varying[key] = [json.loads(val) for val in sorted(vals)]
        table = ds.dataset(files, format='parquet', schema=schema).to_table()
        unique_cols = ['key'] if table_name == 'models' else ['key', 'xmin', 'ymin']
        dup = table.group_by(unique_cols).aggregate([('group', 'count')])
        dup = dup.filter(pa.compute.greater(dup['group_count'], 1))
        if dup.num_rows > 0:
            raise ValueError(f'merge_run: {dup.num_rows} {table_name} rows ({unique_cols}) are in more than one '
                             f'file, e.g. {dup.slice(0, 5).to_pylist()}')
        table = _spatial_sort(table)
        bounds = [np.nanmin(table[col].to_numpy(zero_copy_only=False)) for col in ['xmin', 'ymin']] + \
            [np.nanmax(table[col].to_numpy(zero_copy_only=False)) for col in ['xmax', 'ymax']]
        geo['columns']['geometry']['bbox'] = [float(val) for val in bounds]
        merged = {'source': os.path.abspath(run_dir), 'region': region,
                  'date': datetime.datetime.now().isoformat(timespec='seconds'), 'code': code_version(),
                  'n_jobs': len(files), 'n_rows': table.num_rows, 'groups_without_tables': without_tables,
                  'unfinished_jobs_left_out': unfinished,
                  'sort': 'Hilbert index (order 16, over the extent of the rows) of the center of each row\'s '
                          'bounds, then t_DEM, key' + (', ymin, xmin' if table_name == 'blocks' else '')
                          + '; rows without bounds last',
                  'row_group_size': sizes[table_name]}
        write_parquet(table, out_files[table_name], row_group_size=sizes[table_name],
                      metadata={'fit_DEM_bias': {**common, 'varying': varying, 'merged': merged}, 'geo': geo})
        out[table_name] = out_files[table_name]
        if VERBOSE:
            print(f'merge_run: {table.num_rows} {table_name} rows from {len(files)} jobs -> {out_files[table_name]}')
    return out


def main(argv=None):
    import sys
    import argparse
    parser = argparse.ArgumentParser(
        description="Tables of DEM bias fits (fit_DEM_bias.py --out_dir).  export: write DEMs' models from the "
                    "models tables as h5 files (the format of eval_model.read_DEM_biases; DEM - surface) with "
                    "companion json files (plane, dh/dt, statistics).  merge: merge a run's per-job tables into "
                    "<region>_models.parquet and <region>_blocks.parquet, sorted spatially.")
    sub = parser.add_subparsers(dest='command', required=True)
    p_merge = sub.add_parser('merge', help="merge a run's per-job tables into one models and one blocks file")
    p_merge.add_argument('run_dir', help='the run directory (fit_DEM_bias --out_dir): its models/ and blocks/')
    p_merge.add_argument('--region', required=True, help='region name, for <region>_models.parquet and '
                         '<region>_blocks.parquet (e.g. AA, GL)')
    p_merge.add_argument('--out_dir', help='directory for the merged files (default: run_dir)')
    p_merge.add_argument('--overwrite', action='store_true', help='replace existing merged files')
    p_merge.add_argument('--models_row_group_size', type=int, default=MERGED_ROW_GROUP_SIZE['models'])
    p_merge.add_argument('--blocks_row_group_size', type=int, default=MERGED_ROW_GROUP_SIZE['blocks'])
    p_export = sub.add_parser('export', help="write DEMs' models as h5 and json files")
    p_export.add_argument('models', nargs='+', help='models tables (files or glob patterns)')
    p_export.add_argument('--DEM', action='append', required=True,
                          help='a DEM file (of any resolution) or key (2-m name); repeat for several')
    p_export.add_argument('--out_file', '-o', help='output h5 file (for one DEM)')
    p_export.add_argument('--out_dir', '-d', default='.',
                          help='output directory, for files named <key>_bias.h5 (default: the current directory)')
    args = parser.parse_args(argv)
    if args.command == 'merge':
        merge_run(args.run_dir, args.region, out_dir=args.out_dir, overwrite=args.overwrite,
                  row_group_size={'models': args.models_row_group_size, 'blocks': args.blocks_row_group_size},
                  VERBOSE=True)
        return 0
    if args.command == 'export':
        if args.out_file is not None and len(args.DEM) > 1:
            parser.error('--out_file is for one DEM; use --out_dir')
        models = DEMBiasModels(args.models, keys=args.DEM)
        n_missing = 0
        for DEM in args.DEM:
            row = models.row(DEM)
            if row is None:
                print(f'DEM_bias_tables export: no fit for {DEM}', file=sys.stderr)
                n_missing += 1
                continue
            out_file = args.out_file or os.path.join(args.out_dir, h5_name(row['key']))
            os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
            print(export_h5(row, out_file))
        return 1 if n_missing > 0 else 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
