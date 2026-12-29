'''
fit_DEM_bias group runs and their tables (DEM_bias_tables): the models and blocks GeoParquet files of a group of
synthetic DEMs, their schemas, the correction evaluated from a models row, the block statistics, the screen
reading the blocks file, skipping finished groups, failed table rows, and the command line
'''
import os
import json
import importlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import pointCollection as pc

fdb = importlib.import_module('altimetryFit.fit_DEM_bias')
tables = importlib.import_module('altimetryFit.DEM_bias_tables')
# the synthetic strip, data, and transform of the fit tests
syn = importlib.import_module('test_fit_DEM_bias')

NAME = 'SETSM_s2s041_WV01_2021010{k}_1020010000000000_1020010000000001_32m_lsf_seg1_dem.tif'


def _group(monkeypatch, tmp_path, n_fit=2, nan_DEM=True):
    '''n_fit synthetic DEMs side by side (6 km apart), and one with no valid data; a fake read and setup'''
    rng = np.random.default_rng(5)
    files, times = [], {}
    for k in range(n_fit + int(nan_DEM)):
        DEM = syn._DEM()
        DEM.x = DEM.x + k*6000.
        if k == n_fit:
            DEM.z[:] = np.nan
        f = str(tmp_path / NAME.format(k=k))
        DEM.to_geotif(f, srs_epsg=3031)
        files.append(f)
        times[f] = syn.T_DEM + 0.5*k
    monkeypatch.setattr(fdb, 'get_ATC_xform', lambda *a, **k: (syn.XFORM, None))
    monkeypatch.setattr(fdb, 'DEM_acquisition_time', lambda f, **k: (times[f], None, 'test'))
    by = np.unique(np.floor((syn.Y0 + np.arange(-19900., 19900., 100.))/2.e4).astype(int))
    D, _ = syn._data(rng, rates={b: r for b, r in zip(by, [-0.5, 1.5, 0.3])}, n_tracks=150)
    D.x = D.x + rng.uniform(0, 6000.*max(n_fit - 1, 0), D.size)
    monkeypatch.setattr(fdb, 'read_ICESat2_for_regions', lambda *a, **k: D.copy())
    monkeypatch.setattr(fdb, 'setup_inputs', lambda *a, **k: (([], None), {'root': '/fake/ATL06T', 'version': 'v0'},
                                                               None, None))
    return files


def test_group_tables(monkeypatch, tmp_path):
    files = _group(monkeypatch, tmp_path)
    out_dir = str(tmp_path / 'run')
    res = fdb.fit_DEM_group(files, out_dir, 'g0', hemisphere=-1, sigma_corr=0.1, save_points=True)
    assert [r['status'] for r in res] == ['fit', 'fit', 'no_data']
    # the data are not kept
    assert all('data' not in r for r in res)
    assert tables.job_done(out_dir, 'g0')
    import geopandas as gpd
    models = gpd.read_parquet(os.path.join(out_dir, 'models', 'g0.parquet'))
    blocks = gpd.read_parquet(os.path.join(out_dir, 'blocks', 'g0.parquet'))
    points = pd.read_parquet(os.path.join(out_dir, 'points', 'g0.parquet'))
    assert list(models.columns) == tables.MODEL_SCHEMA.names
    assert list(blocks.columns) == tables.BLOCK_SCHEMA.names
    assert models.crs.to_epsg() == 3031 and blocks.crs.to_epsg() == 3031
    assert list(models.key) == [fdb.get_2m_filename(f) for f in files]
    assert (models.group == 'g0').all() and (models.ATL06T_version == 'v0').all()
    assert json.loads(models.fit_params[0])['sigma_corr'] == 0.1
    meta = json.loads(pq.read_schema(os.path.join(out_dir, 'models', 'g0.parquet')).metadata[b'fit_DEM_bias'])
    assert meta['group'] == 'g0' and meta['fit_params']['max_dt'] == 1.5
    assert meta['sign_convention'] == tables.SIGN_CONVENTION
    meta = json.loads(pq.read_schema(os.path.join(out_dir, 'blocks', 'g0.parquet')).metadata[b'fit_DEM_bias'])
    assert meta['sign_convention'] == tables.SIGN_CONVENTION
    fit = models[models.status == 'fit']
    # the outlines are the strips' extents on 1-km blocks (the strips have valid data everywhere)
    for f, outline in zip(files, fit.geometry):
        DEM = fdb.read_DEM(f)[0]
        snapped = [np.floor(np.min(DEM.x)/1000.)*1000., np.floor(np.min(DEM.y)/1000.)*1000.,
                   (np.floor(np.max(DEM.x)/1000.) + 1)*1000., (np.floor(np.max(DEM.y)/1000.) + 1)*1000.]
        assert np.allclose(outline.bounds, snapped)
        assert np.isclose(outline.area, (snapped[2] - snapped[0])*(snapped[3] - snapped[1]))
    assert models.geometry[2] is None
    # the bias and the dh/dt from each row match the fit's at its data
    for _, row in fit.iterrows():
        P = points[points.key == row.key]
        bias = tables.eval_bias(row, P.x.values, P.y.values)
        assert np.allclose(bias, P.bias_plane + P.bias_jitter + P.bias_stripe, atol=1.e-4)
        assert np.allclose([row.plane_x0, row.plane_y0], row.xform_origin)
        dz_rate = tables.eval_dh_dt(row, P.x.values, P.y.values)*(P.time.values - row.t_DEM)
        assert np.allclose(np.nan_to_num(dz_rate), P.dz_rate, atol=1.e-4)
        assert len(row.dh_dt) == row.n_rate_blocks == len(row.dh_dt_xmin) == len(row.dh_dt_N)
        B = blocks[blocks.key == row.key]
        assert B.N_points.sum() == row.N_points == len(P)
        assert B.N_points_edited.sum() == row.N_points - row.N_data
        assert row.n_rate_blocks == np.isfinite(B.dh_dt).sum()
        # the block statistics, recomputed from the points
        for _, b in B.iterrows():
            ii = (P.x >= b.xmin) & (P.x < b.xmax) & (P.y >= b.ymin) & (P.y < b.ymax)
            assert ii.sum() == b.N_points
            assert np.isclose(b.RDE, tables_RDE(P.r[ii]), atol=1.e-5)
            assert np.isclose(b.bias_std, np.std((P.bias_plane + P.bias_jitter + P.bias_stripe)[ii]), atol=1.e-4)
            assert np.isclose(b.bias_mean, np.mean((P.bias_plane + P.bias_jitter + P.bias_stripe)[ii]), atol=1.e-4)
            assert b.geometry.equals(tables_box(b))
        # the block rates are the models row's (true: -0.5, 1.5, 0.3 m/yr by y block)
        assert np.nanmax(np.abs(B.dh_dt)) < 2.
        rates = dict(zip(zip(row.dh_dt_xmin, row.dh_dt_ymin), row.dh_dt))
        assert all(np.isclose(rates[(b.xmin, b.ymin)], b.dh_dt) if np.isfinite(b.dh_dt) else (b.xmin, b.ymin) not in rates
                   for _, b in B.iterrows())
    # the block screen reads the blocks file: every block is bad with RDE_max=0
    from altimetryFit.DEM_block_stats import DEMBlockScreen
    screen = DEMBlockScreen(os.path.join(out_dir, 'blocks', '*.parquet'), RDE_max=0., N_min=1, VERBOSE=False)
    assert set(screen.bad) == set(fit.key)
    assert not np.any(screen.keep(files[0], points.x.values, points.y.values)[points.key == fit.key.iloc[0]])


def tables_RDE(x):
    from altimetryFit.DEM_block_stats import RDE
    return RDE(np.asarray(x, dtype=float))


def tables_box(b):
    import shapely
    return shapely.box(b.xmin, b.ymin, b.xmax, b.ymax)


def test_done_groups_are_skipped(monkeypatch, tmp_path):
    files = _group(monkeypatch, tmp_path, n_fit=1, nan_DEM=False)
    out_dir = str(tmp_path / 'run')
    assert fdb.fit_DEM_group(files, out_dir, 'g1', hemisphere=-1) is not None
    model_file = os.path.join(out_dir, 'models', 'g1.parquet')
    mtime = os.stat(model_file).st_mtime_ns
    assert fdb.fit_DEM_group(files, out_dir, 'g1', hemisphere=-1) is None
    assert os.stat(model_file).st_mtime_ns == mtime
    # with the blocks file gone the group is not done
    os.remove(os.path.join(out_dir, 'blocks', 'g1.parquet'))
    assert not tables.job_done(out_dir, 'g1')
    assert fdb.fit_DEM_group(files, out_dir, 'g1', hemisphere=-1) is not None
    assert fdb.fit_DEM_group(files, out_dir, 'g1', hemisphere=-1, replace=True) is not None
    # no temporary files are left
    assert sorted(os.listdir(os.path.join(out_dir, 'models'))) == ['g1.parquet']


def test_failed_block_rows_are_errors(monkeypatch, tmp_path):
    files = _group(monkeypatch, tmp_path, n_fit=2, nan_DEM=False)
    real = tables.block_rows
    bad_key = fdb.get_2m_filename(files[1])

    def block_rows(result, **kwargs):
        if result['key'] == bad_key:
            raise RuntimeError('broken')
        return real(result, **kwargs)
    monkeypatch.setattr(tables, 'block_rows', block_rows)
    out_dir = str(tmp_path / 'run')
    res = fdb.fit_DEM_group(files, out_dir, 'g2', hemisphere=-1)
    assert [r['status'] for r in res] == ['fit', 'error']
    assert 'broken' in res[1]['message']
    models = pd.read_parquet(os.path.join(out_dir, 'models', 'g2.parquet'))
    blocks = pd.read_parquet(os.path.join(out_dir, 'blocks', 'g2.parquet'))
    assert list(models.status) == ['fit', 'error']
    assert set(blocks.key) == {fdb.get_2m_filename(files[0])}


def test_empty_group(monkeypatch, tmp_path):
    '''a group with no fits still writes both tables, with their schemas'''
    files = _group(monkeypatch, tmp_path, n_fit=0, nan_DEM=True)
    out_dir = str(tmp_path / 'run')
    res = fdb.fit_DEM_group(files, out_dir, 'g3', hemisphere=1)
    assert [r['status'] for r in res] == ['no_data']
    assert pq.read_schema(os.path.join(out_dir, 'blocks', 'g3.parquet')).names == tables.BLOCK_SCHEMA.names
    assert pq.read_table(os.path.join(out_dir, 'blocks', 'g3.parquet')).num_rows == 0
    models = pq.read_table(os.path.join(out_dir, 'models', 'g3.parquet'))
    assert models.schema.names == tables.MODEL_SCHEMA.names and models.num_rows == 1
    assert json.loads(models.schema.metadata[b'geo'])['columns']['geometry']['crs']['id']['code'] == 3413


def test_eval_bias_and_dh_dt():
    '''plane + jitter + stripe, with a rotated along-track frame; dh/dt by block'''
    c, s = np.cos(0.3), np.sin(0.3)
    row = {'status': 'fit', 'xform_origin': [1000., -2000.], 'xform_basis_vectors': [c, -s, s, c],
           'plane_x_slope': 0.2, 'plane_y_slope': -0.1, 'plane_offset': 1.5, 'plane_x0': 1000., 'plane_y0': -2000.,
           'dh_dt_block_size': 2000., 'dh_dt_xmin': [0., 2000.], 'dh_dt_ymin': [-2000., -2000.],
           'dh_dt': [-0.5, 0.7],
           'jitter_x0': -5000., 'jitter_dx': 500., 'jitter_z': np.linspace(-1, 1, 21),
           'stripe_y0': -2000., 'stripe_dy': 1000., 'stripe_z': np.array([0., 0.5, 1., 0.5, 0.])}
    x = np.array([1000., 2000., 0.])
    y = np.array([-2000., -1500., -3000.])
    dx, dy = x - 1000., y + 2000.
    x_atc, y_atc = dx*c + dy*s, -dx*s + dy*c
    expected = (0.2*dx - 0.1*dy)/1000. + 1.5 + np.interp(x_atc, -5000. + 500.*np.arange(21), row['jitter_z']) \
        + np.interp(y_atc, -2000. + 1000.*np.arange(5), row['stripe_z'])
    assert np.allclose(tables.eval_bias(row, x, y), expected)
    assert np.all(np.isnan(tables.eval_bias({'status': 'no_data'}, x, y)))
    assert np.allclose(tables.eval_dh_dt(row, x, y), [-0.5, 0.7, np.nan], equal_nan=True)


def test_command_line(tmp_path):
    lst = tmp_path / 'AA_E-1200_N300_2021.txt'
    lst.write_text('# a group\n/a/one.tif\n\n/a/two.tif\n')
    args = fdb.parse_inputs(['--DEM_list', str(lst), '--out_dir', str(tmp_path), '--ATL06T', '/x'])
    assert args.DEM_files == ['/a/one.tif', '/a/two.tif'] and args.group == 'AA_E-1200_N300_2021'
    with pytest.raises(SystemExit):
        fdb.parse_inputs(['a.tif', 'b.tif', '--ATL06T', '/x'])
    with pytest.raises(SystemExit):
        fdb.parse_inputs(['a.tif', 'b.tif', '--out_dir', str(tmp_path), '--ATL06T', '/x'])
    with pytest.raises(SystemExit):
        fdb.parse_inputs(['--DEM_list', str(lst), '--out_dir', str(tmp_path), '-o', 'x.h5', '--ATL06T', '/x'])
    args = fdb.parse_inputs(['a.tif', '--ATL06T', '/x', '-o', 'x.h5'])
    assert args.DEM_files == ['a.tif'] and args.out_dir is None


def test_reader_and_export(monkeypatch, tmp_path):
    files = _group(monkeypatch, tmp_path)
    out_dir = str(tmp_path / 'run')
    fdb.fit_DEM_group(files, out_dir, 'g4', hemisphere=-1, sigma_corr=0.1, save_points=True)
    models_glob = os.path.join(out_dir, 'models', '*.parquet')
    points = pd.read_parquet(os.path.join(out_dir, 'points', 'g4.parquet'))
    M = tables.DEMBiasModels(models_glob)
    assert len(M.models) == 2
    # the 16-m file of a strip finds the strip's model; other DEMs have none
    f16 = files[0].replace('_32m_', '_16m_')
    P = points[points.key == tables.strip_key(files[0])]
    assert np.allclose(M.bias(f16, P.x.values, P.y.values), P.bias_plane + P.bias_jitter + P.bias_stripe, atol=1.e-4)
    assert np.all(np.isnan(M.bias(NAME.format(k=7), P.x.values[:3], P.y.values[:3])))
    # rows selected by keys, bounds and status; as a GeoDataFrame
    row = M.row(files[1])
    assert list(tables.read_models(models_glob, keys=[files[1]]).key) == [row.key]
    east = [[row.xmax - 500., row.xmax - 100.], [row.ymin + 100., row.ymin + 500.]]
    assert list(tables.read_models(models_glob, bounds=east).key) == [row.key]
    assert len(tables.read_models(models_glob, status=None)) == 3
    gdf = tables.read_models(models_glob, geo=True)
    assert gdf.crs.to_epsg() == 3031 and np.allclose(gdf.geometry.iloc[0].bounds, M.models.iloc[0][['xmin', 'ymin', 'xmax', 'ymax']].astype(float))
    # export to h5 + json: read_DEM_biases' jitter and stripe, plus the json's plane, give the table's bias
    out_h5 = str(tmp_path / 'export' / 'one.h5')
    assert tables.main(['export', models_glob, '--DEM', f16, '-o', out_h5]) == 0
    from altimetryFit.eval_model import read_DEM_biases, eval_DEM_biases
    _, _, bias_models, DEM_names = read_DEM_biases(out_h5)
    assert DEM_names[0] == files[0]
    E = pc.data().from_dict({'x': P.x.values, 'y': P.y.values, 'sensor': np.zeros(len(P))})
    eval_DEM_biases(E, bias_models)
    with open(out_h5.replace('.h5', '.json')) as fh:
        S = json.load(fh)
    plane = S['plane']
    assert np.allclose([plane['x0'], plane['y0']], row_origin(M, files[0]))
    bias_plane = plane['offset'] + (plane['x_slope']*(E.x - plane['x0']) + plane['y_slope']*(E.y - plane['y0']))/1000.
    assert np.allclose(E.jitter_bias + E.stripe_bias + bias_plane, P.bias_plane + P.bias_jitter + P.bias_stripe,
                       atol=1.e-4)
    assert len(S['rates']) == S['stats']['n_rate_blocks'] and 'DEM - surface' in S['sign_convention']
    # several DEMs to a directory; a DEM without a fit is reported
    assert tables.main(['export', models_glob, '--DEM', files[0], '--DEM', files[1], '-d', str(tmp_path / 'ex')]) == 0
    assert sorted(os.listdir(tmp_path / 'ex')) == sorted(
        [tables.h5_name(tables.strip_key(f)) for f in files[:2]]
        + [tables.h5_name(tables.strip_key(f)).replace('.h5', '.json') for f in files[:2]])
    assert tables.main(['export', models_glob, '--DEM', files[2], '-d', str(tmp_path / 'ex2')]) == 1


def row_origin(M, DEM_file):
    return np.asarray(M.row(DEM_file).xform_origin)


def test_apply_DEM_bias_models(monkeypatch, tmp_path):
    '''read_DEM_data's opt-in correction: z - bias for DEMs with a model (any resolution), unchanged without one'''
    from altimetryFit.read_DEM_data import apply_DEM_bias_models
    files = _group(monkeypatch, tmp_path)
    out_dir = str(tmp_path / 'run')
    fdb.fit_DEM_group(files, out_dir, 'g5', hemisphere=-1, sigma_corr=0.1)
    M = tables.DEMBiasModels(os.path.join(out_dir, 'models', '*.parquet'))
    rng = np.random.default_rng(2)
    D = []
    for f in [files[0].replace('_32m_', '_16m_'), files[1], NAME.format(k=7)]:
        x = syn.X0 + rng.uniform(-4000., 4000., 50)
        y = syn.Y0 + rng.uniform(-15000., 15000., 50)
        Di = pc.data().from_dict({'x': x, 'y': y, 'z': np.full(50, 1000.)})
        Di.filename = f
        D.append(Di)
    n_corrected, no_model = apply_DEM_bias_models(D, M)
    assert n_corrected == 2 and no_model == [NAME.format(k=7)]
    for Di in D[:2]:
        bias = M.bias(Di.filename, Di.x, Di.y)
        assert np.all(np.isfinite(bias)) and np.std(bias) > 0
        assert np.allclose(Di.DEM_bias_corr, bias) and np.allclose(Di.z, 1000. - bias)
    assert np.all(D[2].z == 1000.) and np.all(D[2].DEM_bias_corr == 0)


def test_hilbert_index():
    '''the Hilbert index visits every cell of the grid once, moving to a neighboring cell at each step'''
    order = 4
    ix, iy = [val.ravel() for val in np.meshgrid(np.arange(2**order), np.arange(2**order))]
    d = tables.hilbert_index(ix, iy, order=order)
    assert np.array_equal(np.sort(d), np.arange(4**order))
    path = np.argsort(d)
    assert np.all(np.abs(np.diff(ix[path])) + np.abs(np.diff(iy[path])) == 1)
    # rows without bounds sort last
    s = tables.spatial_index(np.array([0., np.nan, 10.]), np.array([0., np.nan, 0.]),
                             np.array([1., np.nan, 11.]), np.array([1., np.nan, 1.]))
    assert s[1] == np.iinfo(np.int64).max and s[0] < s[1] and s[2] < s[1]


def _merge_run(monkeypatch, tmp_path):
    '''two finished jobs (one DEM; one DEM and one without data) and a groups file listing a third group'''
    files = _group(monkeypatch, tmp_path)
    run_dir = str(tmp_path / 'run')
    fdb.fit_DEM_group(files[:1], run_dir, 'T_g0', hemisphere=-1, sigma_corr=0.1)
    fdb.fit_DEM_group(files[1:], run_dir, 'T_g1', hemisphere=-1, sigma_corr=0.1)
    pd.DataFrame({'group': ['T_g0', 'T_g1', 'T_g2']}).to_parquet(os.path.join(run_dir, 'groups.parquet'))
    return files, run_dir


def test_merge_run(monkeypatch, tmp_path):
    files, run_dir = _merge_run(monkeypatch, tmp_path)
    out = tables.merge_run(run_dir, 'T', row_group_size={'models': 1, 'blocks': 2})
    assert out == tables.merged_files(run_dir, 'T')
    assert out['models'] == os.path.join(run_dir, 'T_models.parquet')
    for name, schema in tables.MERGED_TABLES.items():
        merged = pq.read_table(out[name])
        jobs = pq.read_table([os.path.join(run_dir, name, f'T_g{k}.parquet') for k in range(2)], schema=schema)
        assert merged.schema.names == schema.names and merged.num_rows == jobs.num_rows
        # the same rows, sorted spatially, in row groups of the size asked for
        cols = ['key'] if name == 'models' else ['key', 'xmin', 'ymin']
        a = merged.to_pandas().sort_values(cols).reset_index(drop=True)
        b = jobs.to_pandas().sort_values(cols).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
        s = tables.spatial_index(*[merged[col].to_numpy(zero_copy_only=False) for col in ['xmin', 'ymin', 'xmax', 'ymax']])
        assert np.all(np.diff(s) >= 0)
        assert pq.ParquetFile(out[name]).metadata.num_row_groups == int(np.ceil(merged.num_rows/(1 if name == 'models' else 2)))
        meta = json.loads(pq.read_schema(out[name]).metadata[b'fit_DEM_bias'])
        assert meta['sign_convention'] == tables.SIGN_CONVENTION and 'group' not in meta
        assert 'group' not in meta['varying'] and meta['fit_params']['sigma_corr'] == 0.1
        assert meta['merged']['n_jobs'] == 2 and meta['merged']['groups_without_tables'] == ['T_g2']
        geo = json.loads(pq.read_schema(out[name]).metadata[b'geo'])
        assert geo['columns']['geometry']['crs']['id']['code'] == 3031
    # the DEM without data has no bounds: it is last
    models = pd.read_parquet(out['models'])
    assert models.status.iloc[-1] == 'no_data' and np.isnan(models.xmin.iloc[-1])
    # readers give the same models from the merged file as from the per-job files, also within bounds
    jobs_glob = os.path.join(run_dir, 'models', '*.parquet')
    for bounds in [None, [[models.xmin[0] + 100., models.xmin[0] + 500.], [models.ymin[0] + 100., models.ymin[0] + 500.]]]:
        a = tables.read_models(out['models'], bounds=bounds).sort_values('key').reset_index(drop=True)
        b = tables.read_models(jobs_glob, bounds=bounds).sort_values('key').reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
    assert len(tables.read_models(out['models'], bounds=bounds)) == 1
    M = tables.DEMBiasModels(out['models'])
    x, y = models.xmin[0] + np.array([600., 900.]), models.ymin[0] + np.array([700., 1500.])
    assert np.allclose(M.bias(files[0], x, y), tables.DEMBiasModels(jobs_glob).bias(files[0], x, y))
    # the block screen reads the merged blocks file
    from altimetryFit.DEM_block_stats import DEMBlockScreen
    for kw in [{}, {'bounds': bounds}]:
        a = DEMBlockScreen(out['blocks'], RDE_max=1.e-6, N_min=1, **kw)
        b = DEMBlockScreen(os.path.join(run_dir, 'blocks', '*.parquet'), RDE_max=1.e-6, N_min=1, **kw)
        assert a.bad == b.bad and len(a.bad) > 0


def test_merge_run_checks(monkeypatch, tmp_path):
    files, run_dir = _merge_run(monkeypatch, tmp_path)
    out = tables.merge_run(run_dir, 'T')
    with pytest.raises(FileExistsError):
        tables.merge_run(run_dir, 'T')
    # a job with a blocks file and no models file is left out (and recorded); the command line merges
    import shutil
    shutil.copy(os.path.join(run_dir, 'blocks', 'T_g0.parquet'), os.path.join(run_dir, 'blocks', 'T_g3.parquet'))
    out_dir = str(tmp_path / 'merged')
    assert tables.main(['merge', run_dir, '--region', 'T', '--out_dir', out_dir]) == 0
    meta = json.loads(pq.read_schema(os.path.join(out_dir, 'T_blocks.parquet')).metadata[b'fit_DEM_bias'])
    assert meta['merged']['unfinished_jobs_left_out'] == ['T_g3']
    assert pq.read_table(os.path.join(out_dir, 'T_blocks.parquet')).num_rows == pq.read_table(out['blocks']).num_rows
    # a DEM in two jobs is an error
    shutil.copy(os.path.join(run_dir, 'models', 'T_g0.parquet'), os.path.join(run_dir, 'models', 'T_g3.parquet'))
    with pytest.raises(ValueError, match='more than one'):
        tables.merge_run(run_dir, 'T', overwrite=True)
    # so is a models file without its blocks file
    os.remove(os.path.join(run_dir, 'blocks', 'T_g3.parquet'))
    with pytest.raises(ValueError, match='no blocks file'):
        tables.merge_run(run_dir, 'T', overwrite=True)
