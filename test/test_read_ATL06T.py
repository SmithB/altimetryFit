'''
read_ICESat2 from an ATL06T GeoParquet database (altimetryData.atl06t): a small database of two synthetic
tracks, built with altimetryData's own writer, read through read_ICESat2 and through its pieces
'''
import importlib
import json
import os

import numpy as np
import pytest
import pointCollection as pc

atl06t = pytest.importorskip('altimetryData.atl06t')
pytest.importorskip('s2geometry')
import pyarrow as pa
import pyarrow.parquet as pq
# the module, not the function that altimetryFit/__init__ exports under the same name
r2 = importlib.import_module('altimetryFit.read_ICESat2')


XY0 = (-170000., -2280000.)            # Jakobshavn, EPSG:3413
CYCLE = 11
DT0 = (np.datetime64('2021-05-01') - np.datetime64('2018-01-01')) / np.timedelta64(1, 's')


def _tracks():
    '''two along-track lines (one beam pair) of 20 m segments crossing the box, as tile fields'''
    n = 1500
    cols = {f: np.zeros(2*n) for f in atl06t.TILE_FIELDS}
    s = np.arange(n)*20.
    for k, (lr, dx) in enumerate([(0, -45.), (1, 45.)]):
        sl = slice(k*n, (k+1)*n)
        cols['x'][sl] = XY0[0] - 15000. + s*0.6 + dx
        cols['y'][sl] = XY0[1] - 12000. + s*0.8
        cols['x_atc'][sl] = 1.0e7 + s + 0.1234567
        cols['delta_time'][sl] = DT0 + s/7000.
        cols['segment_id'][sl] = 500000 + np.arange(n)
        cols['LR'][sl] = lr
        cols['spot'][sl] = 1 + 2*lr
    cols['h_li'] = 1000. + 0.01*cols['x_atc'] % 7 + np.sin(cols['x_atc']/300.)
    cols['dh_fit_dx'] = np.cos(cols['x_atc']/300.)/300.
    cols['h_li_sigma'][:] = 0.05
    cols['rgt'][:] = 1234
    cols['cycle_number'][:] = CYCLE
    cols['BP'][:] = 2
    cols['n_fit_photons'][:] = 100
    cols['w_surface_window_final'][:] = 3.
    cols['n_pixels'][:] = 16
    cols['valid'][:] = 1
    cols['bsnow_conf'][3] = np.nan
    return cols


@pytest.fixture(scope='module')
def database(tmp_path_factory):
    '''a one-version ATL06T database of the tracks (2021 closed), and the tracks'''
    root = tmp_path_factory.mktemp('ATL06T')
    cols = _tracks()
    table = atl06t.table_from_tile(cols, 'Arctic')
    work = root / 'work'
    vdir = root / 'v2026-12-17'
    os.makedirs(vdir)
    cell7 = atl06t.s2.parent(table.column('cell_id').to_numpy(), 7)
    for c in np.unique(cell7):
        part = work / f'S{int(c):016X}.parquet'
        os.makedirs(work, exist_ok=True)
        sub = table.filter(pa.array(cell7 == c)).replace_schema_metadata(
            {'atl06t_partition': json.dumps({'granules': ['ATL06_20210501000000_12341103_007_01.h5']})})
        pq.write_table(sub, part)
        atl06t.build_file({'version_dir': str(vdir), 'year': 2021, 'cycle': None, 'cell': int(c),
                           'region': 'Arctic', 'release': '007', 'partitions': [str(part)], 'base': [],
                           'record': str(work / f'{int(c)}.json'), 'code': {}, 'complete': {CYCLE: True}})
    with open(vdir / 'version.json', 'w') as fh:
        json.dump({'crs': 'EPSG:3413', 'years': {'2021': 'closed'},
                   'cycles': {str(CYCLE): {'rows': table.num_rows, 'complete': True}}}, fh)
    atl06t.publish(str(root), 'v2026-12-17')
    return str(root), cols


def test_source_and_root(database):
    root, _ = database
    assert r2.is_ATL06T_root(root) and not r2.is_ATL06T_root(os.path.join(root, 'v2026-12-17', 'version.json'))
    assert r2.ATL06T_source(root) == {'root': root, 'version': 'current', 'exclude_incomplete': False}
    gI = {'ICESat2_ATL06T': {'root': root}, 'DEM': 'x'}
    assert r2.pin_ATL06T_version(gI) == 'v2026-12-17'
    assert gI['ICESat2_ATL06T']['version'] == 'v2026-12-17'
    assert r2.pin_ATL06T_version({'ICESat2': ['a']}) is None


def test_read_ATL06T(database):
    root, cols = database
    W = {'x': 18000., 'y': 18000.}
    D, version = r2.read_ATL06T(XY0, W, root)
    assert version == 'v2026-12-17'
    assert set(D.fields) == set(r2.ATL06T_FIELDS) | {'x', 'y'}
    assert all(getattr(D, f).dtype == np.float64 for f in D.fields)
    inside = (np.abs(cols['x'] - XY0[0]) <= 9000) & (np.abs(cols['y'] - XY0[1]) <= 9000)
    assert D.size == inside.sum()
    i = np.argsort(D.delta_time + 1e3*D.LR)
    j = np.argsort(cols['delta_time'][inside] + 1e3*cols['LR'][inside])
    assert np.all(np.abs(D.h_li[i] - cols['h_li'][inside][j]) <= 2.**-11)
    assert np.all(np.abs(D.x_atc[i] - cols['x_atc'][inside][j]) <= 2.**-11)
    assert np.array_equal(D.delta_time[i], cols['delta_time'][inside][j])
    assert np.all(D.cycle_number == CYCLE)
    # other fields, on request
    D, _ = r2.read_ATL06T(XY0, W, root, fields=['h_li', 'valid', 'y_atc'])
    assert set(D.fields) == {'x', 'y', 'h_li', 'valid', 'y_atc'} and np.all(D.valid == 1)
    # outside the time range: nothing
    D, _ = r2.read_ATL06T(XY0, W, root, t_range=[2022., 2023.])
    assert D is None


def test_read_ICESat2_matches_tile_fields(database):
    '''read_ICESat2 gives the same result from the database as from the same rows given as tile data'''
    root, cols = database
    W = {'x': 18000., 'y': 18000.}
    kw = dict(cplx_accept_threshold=0.25, blockmedian_scale=100., t_range=[2021., 2022.])
    D_db = r2.read_ICESat2(XY0, W, [], archive={'root': root}, **kw)
    # the same rows (rounded as in the database), handed to read_ICESat2's processing through a fake reader
    D_ref, _ = r2.read_ATL06T(XY0, W, root)

    class FakeIndex:
        def from_file(self, f):
            return self

        def query_xy(self, xy, fields=None):
            return [D_ref]

    orig = pc.geoIndex
    pc.geoIndex = FakeIndex
    try:
        D_tile = r2.read_ICESat2(XY0, W, ['/IS2/cycle_11/GeoIndex.h5'], **kw)
    finally:
        pc.geoIndex = orig
    # one object, holding the two tracks (beams) in turn, each in along-track order
    assert len(D_db) == len(D_tile) == 1
    a, b = D_db[0], D_tile[0]
    assert a.size == b.size > 0 and a.fields == b.fields
    for f in a.fields:
        assert np.allclose(getattr(a, f), getattr(b, f), equal_nan=True), f
    assert set(a.LR) == {0, 1} and np.all(np.diff(a.LR) >= 0)
    for lr in (0, 1):
        assert np.all(np.diff(a.delta_time[a.LR == lr]) > 0)
        assert np.unique(a.sigma_corr[a.LR == lr]).size == 1


def test_read_and_output_fields():
    '''the fields read_ICESat2 reads and returns, for its fields argument and the edits it makes'''
    old_output = ['x', 'y', 'z', 'time', 'delta_time', 'sigma', 'sigma_corr', 'sigma_corr_base', 'rgt', 'cycle',
                  'spot', 'sensor', 'BP', 'LR', 'ref_coelv', 'ref_azimuth', 'seg_azimuth', 'h_li']
    assert r2.ICESat2_output_fields() == old_output
    assert r2.ICESat2_output_fields([]) == [f for f in old_output if f not in r2.ATL06_DEFAULT_FIELDS]
    assert r2.ICESat2_output_fields(['tide_ocean', 'spot', 'h_li']) == \
        [f for f in old_output if f not in ['ref_coelv', 'ref_azimuth', 'seg_azimuth']] + ['tide_ocean']
    assert r2.ICESat2_read_fields([]) == r2.ATL06_EDIT_FIELDS
    every = r2.ICESat2_read_fields(None, cplx_accept_threshold=0.25, blockmedian_scale=100., remove_overlap=True)
    assert every == r2.ATL06_EDIT_FIELDS + r2.ATL06_CPLX_FIELDS + ['x_atc', 'segment_id'] + r2.ATL06_DEFAULT_FIELDS
    assert r2.ICESat2_read_fields(['x_atc', 'tide_ocean', 'h_li'], blockmedian_scale=100.) == \
        r2.ATL06_EDIT_FIELDS + ['x_atc', 'tide_ocean']
    # the fields read before 2026-12-17, less those it never used
    assert set(r2.ATL06T_FIELDS) == set(r2.ATL06_EDIT_FIELDS + r2.ATL06_CPLX_FIELDS + ['x_atc']
                                        + r2.ATL06_DEFAULT_FIELDS)
    assert not {'segment_id', 'sigma_geo_h', 'tide_ocean', 'valid'} & set(r2.ATL06T_FIELDS)
    assert r2.ATL06_field_dict(['h_li', 'x_atc', 'tide_ocean', 'y_atc']) == \
        {None: ['h_li'], 'ground_track': ['x_atc', 'y_atc'], 'geophysical': ['tide_ocean']}
    with pytest.raises(ValueError, match='not_a_field'):
        r2.ATL06_field_dict(['h_li', 'not_a_field'])


def test_read_ICESat2_fields(database, monkeypatch):
    '''read_ICESat2 with fields: the same data, with only the requested fields read and returned'''
    root, _ = database
    W = {'x': 18000., 'y': 18000.}
    kw = dict(cplx_accept_threshold=0.25, blockmedian_scale=100., t_range=[2021., 2022.])
    read = []
    orig = r2.read_ATL06T

    def read_ATL06T(*args, **kwargs):
        read.append(kwargs['fields'])
        return orig(*args, **kwargs)
    monkeypatch.setattr(r2, 'read_ATL06T', read_ATL06T)
    D_def = r2.read_ICESat2(XY0, W, [], archive=root, **kw)
    D_none = r2.read_ICESat2(XY0, W, [], archive=root, fields=[], **kw)
    D_more = r2.read_ICESat2(XY0, W, [], archive=root, fields=['y_atc', 'spot'], **kw)
    assert read == [r2.ATL06T_FIELDS, r2.ATL06_EDIT_FIELDS + r2.ATL06_CPLX_FIELDS + ['x_atc'],
                    r2.ATL06_EDIT_FIELDS + r2.ATL06_CPLX_FIELDS + ['x_atc', 'y_atc', 'spot']]
    assert len(D_def) == len(D_none) == len(D_more) == 1
    for a, b, c in zip(D_def, D_none, D_more):
        assert a.fields == r2.ICESat2_output_fields()
        assert b.fields == r2.ICESat2_output_fields([])
        assert c.fields == r2.ICESat2_output_fields(['y_atc', 'spot'])
        assert a.size == b.size == c.size > 0
        for f in b.fields:
            assert np.array_equal(getattr(a, f), getattr(b, f), equal_nan=True), f
            assert np.array_equal(getattr(a, f), getattr(c, f), equal_nan=True), f
        assert np.array_equal(a.spot, c.spot) and np.all(np.isfinite(c.y_atc))


def test_read_ICESat2_tile_fields(database):
    '''the tile reader is asked for the read fields and the positions; a granule reader for them by group'''
    root, _ = database
    W = {'x': 18000., 'y': 18000.}
    D_ref, _ = r2.read_ATL06T(XY0, W, root, fields=r2.ATL06T_FIELDS + ['tide_ocean'])
    asked = []

    class Asked(Exception):
        pass

    class FakeIndex:
        def from_file(self, f):
            return self

        def query_xy(self, xy, fields=None):
            asked.append(fields)
            if isinstance(fields, dict):
                raise Asked()       # a granule read: only the request is checked
            return [D_ref]

    orig = pc.geoIndex
    pc.geoIndex = FakeIndex
    try:
        kw = dict(cplx_accept_threshold=0., blockmedian_scale=None, t_range=[2021., 2022.])
        D = r2.read_ICESat2(XY0, W, ['/IS2/cycle_11/GeoIndex.h5'], fields=['tide_ocean'], **kw)
        with pytest.raises(Asked):
            r2.read_ICESat2(XY0, W, ['/IS2/cycle_11/GeoIndex.h5'], tiled=False, fields=[], **kw)
        with pytest.raises(ValueError, match='not_a_field'):
            r2.read_ICESat2(XY0, W, ['/IS2/cycle_11/GeoIndex.h5'], tiled=False, fields=['not_a_field'], **kw)
    finally:
        pc.geoIndex = orig
    assert asked[0] == r2.ATL06_EDIT_FIELDS + ['tide_ocean', 'latitude', 'longitude', 'x', 'y']
    assert asked[1] == r2.ATL06_field_dict(r2.ATL06_EDIT_FIELDS + ['latitude', 'longitude'])
    assert all(Di.fields == r2.ICESat2_output_fields(['tide_ocean']) for Di in D)


def test_tiles_and_database_together_are_refused(database):
    root, _ = database
    with pytest.raises(ValueError):
        r2.read_ICESat2(XY0, {'x': 1.e4, 'y': 1.e4}, ['/IS2/cycle_11/GeoIndex.h5'], archive=root)


@pytest.fixture(scope='module')
def release(database, tmp_path_factory):
    '''a release directory with the test database as its Arctic database (and no Antarctic one)'''
    root, _ = database
    rel = tmp_path_factory.mktemp('release')
    os.symlink(root, rel / 'Arctic')
    return str(rel)


def test_ATL06T_for_hemisphere(database, release):
    root, _ = database
    assert r2.ATL06T_for_hemisphere(root, 1)['root'] == root
    src = r2.ATL06T_for_hemisphere({'root': release, 'version': 'v2026-12-17'}, 1)
    assert src['root'] == os.path.join(release, 'Arctic') and src['version'] == 'v2026-12-17'
    with pytest.raises(ValueError, match='no ATL06T database for the Antarctic'):
        r2.ATL06T_for_hemisphere(release, -1)
    with pytest.raises(ValueError, match='not in EPSG:3031'):
        r2.ATL06T_for_hemisphere(root, -1)
    with pytest.raises(ValueError, match='hemisphere must be'):
        r2.ATL06T_for_hemisphere(root, 0)


def test_fit_DEM_bias_sources(database, release, tmp_path):
    fdb = importlib.import_module('altimetryFit.fit_DEM_bias')
    root, _ = database
    # --ATL06T: a release directory, the version current now
    gI, src = fdb.ICESat2_sources(ATL06T=release, hemisphere=1)
    assert gI == [] and src == {'root': os.path.join(release, 'Arctic'), 'version': 'v2026-12-17',
                                'exclude_incomplete': False}
    with pytest.raises(FileNotFoundError):
        fdb.ICESat2_sources(ATL06T=release, ATL06T_version='v2030-01-01', hemisphere=1)
    # the geoIndex file's ICESat2_ATL06T entry, or its tiles, which --ATL06T replaces
    gI_file = tmp_path / 'GI.json'
    gI_file.write_text(json.dumps({'ICESat2_ATL06T': {'root': release}, 'DEM': '/x/*.h5'}))
    assert fdb.ICESat2_sources(str(gI_file), hemisphere=1)[1]['root'] == os.path.join(release, 'Arctic')
    tiles = tmp_path / 'cycle_11'
    os.makedirs(tiles)
    (tiles / 'GeoIndex.h5').write_text('')
    gI_file.write_text(json.dumps({'ICESat2': str(tmp_path / 'cycle_*' / 'GeoIndex.h5')}))
    assert fdb.ICESat2_sources(str(gI_file), hemisphere=1) == ([str(tiles / 'GeoIndex.h5')], None)
    gI, src = fdb.ICESat2_sources(str(gI_file), ATL06T=root, hemisphere=1)
    assert gI == [] and src['root'] == root
    gI_file.write_text(json.dumps({'DEM': '/x/*.h5'}))
    with pytest.raises(ValueError, match='no ICESat-2 source'):
        fdb.ICESat2_sources(str(gI_file), hemisphere=1)
    # the command line needs one of the two
    with pytest.raises(SystemExit):
        fdb.parse_inputs(['dem.tif'])
    args = fdb.parse_inputs(['dem.tif', '--ATL06T', release, '-H', '1', '--ATL06T_version', 'v2026-12-17'])
    assert args.ATL06T == release and args.ATL06T_version == 'v2026-12-17' and args.geoIndex_source_file is None


def test_fit_DEM_bias_reads_the_database(database, release):
    '''read_overlapping_ICESat2 over a DEM covering the tracks reads what read_ICESat2 reads from the database'''
    fdb = importlib.import_module('altimetryFit.fit_DEM_bias')
    root, _ = database
    x = XY0[0] + np.arange(-8000., 8001., 100.)
    y = XY0[1] + np.arange(-8000., 8001., 100.)
    DEM = pc.grid.data().from_dict({'x': x, 'y': y, 'z': np.zeros((y.size, x.size)) + 1000.})
    sources = fdb.ICESat2_sources(ATL06T=release, hemisphere=1)
    D = fdb.read_overlapping_ICESat2(DEM, DEM_time=2021.4, max_dt=1.5, sources=sources)
    W = {'x': x[-1] - x[0], 'y': y[-1] - y[0]}
    D_ref = pc.data().from_list(r2.read_ICESat2(XY0, W, [], archive=root, cplx_accept_threshold=0.25,
                                                blockmedian_scale=100., t_range=[2019.9, 2022.9]))
    assert D.size == D_ref.size > 0
    assert np.allclose(np.sort(D.z), np.sort(D_ref.z))
    # the DEM is two years from the data
    assert fdb.read_overlapping_ICESat2(DEM, DEM_time=2023.5, max_dt=1.5, sources=sources) is None


def _half_DEM():
    '''a DEM over the test box, with data only west of x = XY0[0] - 4000'''
    x = XY0[0] + np.arange(-8000., 8001., 100.)
    y = XY0[1] + np.arange(-8000., 8001., 100.)
    z = np.zeros((y.size, x.size)) + 1000.
    z[:, x > XY0[0] - 4000.] = np.nan
    return pc.grid.data().from_dict({'x': x, 'y': y, 'z': z})


def test_DEM_footprint_and_in_footprint():
    fdb = importlib.import_module('altimetryFit.fit_DEM_bias')
    DEM = _half_DEM()
    fp = fdb.DEM_footprint(DEM, res=1000., margin=1)
    # blocks of valid data (centers XY0[0] - 7500 to - 3500: x = XY0[0] - 4000 is valid), and one more block
    # around them
    want = fp.z > 0
    xc = fp.x[np.any(want, axis=0)]
    assert xc.min() == XY0[0] - 8500. and xc.max() == XY0[0] - 2500.
    assert np.all(want[:, np.any(want, axis=0)]) and not np.any(want[:, fp.x > XY0[0] - 2000.])
    assert np.array_equal(r2.in_footprint(fp, np.array([XY0[0] - 5000., XY0[0] - 2100., XY0[0] - 1900., np.nan]),
                                          np.array([XY0[1]] * 4)), [True, True, False, False])
    px, py = r2.footprint_points(fp, spacing=500.)
    assert px.size == 9 * np.sum(want) and np.all(r2.in_footprint(fp, px*0.999 + 0.001*np.round(px/1e3)*1e3, py))
    assert fdb.DEM_footprint(pc.grid.data().from_dict({'x': DEM.x, 'y': DEM.y, 'z': DEM.z + np.nan})) is None


def test_read_ICESat2_footprint(database):
    root, _ = database
    fdb = importlib.import_module('altimetryFit.fit_DEM_bias')
    fp = fdb.DEM_footprint(_half_DEM(), res=1000.)
    W = {'x': 18000., 'y': 18000.}
    kw = dict(cplx_accept_threshold=0.25, blockmedian_scale=None, t_range=[2021., 2022.])
    full = pc.data().from_list(r2.read_ICESat2(XY0, W, [], archive=root, **kw))
    part = pc.data().from_list(r2.read_ICESat2(XY0, W, [], archive=root, footprint=fp, **kw))
    inside = r2.in_footprint(fp, full.x, full.y)
    assert 0 < part.size == inside.sum() < full.size
    key = lambda D: set(zip(np.round(D.delta_time, 6), D.LR))
    assert key(part) == key(full[inside])

    # the tile reader asks only for the bins the footprint meets
    asked = []

    class FakeIndex:
        def from_file(self, f):
            return self

        def query_xy(self, xy, fields=None):
            asked.append(np.c_[xy])
            D, _ = r2.read_ATL06T(XY0, W, root)
            return [D]

    orig = pc.geoIndex
    pc.geoIndex = FakeIndex
    try:
        part_t = pc.data().from_list(r2.read_ICESat2(XY0, W, ['/IS2/cycle_11/GeoIndex.h5'], footprint=fp, **kw))
    finally:
        pc.geoIndex = orig
    bins = asked[0]
    assert set(map(tuple, bins)) == {(x, y) for x in (XY0[0] - 10000., XY0[0]) for y in (XY0[1] - 10000., XY0[1], XY0[1] + 10000.)}
    assert key(part_t) == key(part)


def test_fit_DEM_bias_footprint(database, release):
    fdb = importlib.import_module('altimetryFit.fit_DEM_bias')
    DEM = _half_DEM()
    sources = fdb.ICESat2_sources(ATL06T=release, hemisphere=1)
    D_fp = fdb.read_overlapping_ICESat2(DEM, DEM_time=2021.4, max_dt=1.5, sources=sources)
    D_box = fdb.read_overlapping_ICESat2(DEM, DEM_time=2021.4, max_dt=1.5, sources=sources, footprint_res=0)
    assert D_fp.size < D_box.size
    # the same residuals: every value on the DEM's data is in both
    r_fp = fdb.compute_residuals(D_fp, DEM)
    r_box = fdb.compute_residuals(D_box, DEM)
    assert r_fp.size == r_box.size > 0
    assert np.allclose(np.sort(r_fp.r0), np.sort(r_box.r0))


def test_fit_DEM_bias_union_read(database, release):
    '''one read over the union of two DEMs' regions gives each DEM the data of a read of its own region'''
    fdb = importlib.import_module('altimetryFit.fit_DEM_bias')
    # the tracks cross the west half (the DEM data) between y = XY0[1] -+ 2.7 km: split it at y = XY0[1]
    DEMs = []
    for keep_north in (False, True):
        DEM = _half_DEM()
        DEM.z[(DEM.y > XY0[1]) != keep_north, :] = np.nan
        DEMs.append(DEM)
    sources = fdb.ICESat2_sources(ATL06T=release, hemisphere=1)
    regions = [fdb.DEM_read_region(DEM) for DEM in DEMs]
    D_union = fdb.read_ICESat2_for_regions(regions, [2019.9, 2022.9], sources)
    for DEM, region in zip(DEMs, regions):
        D_one = fdb.read_ICESat2_for_regions([region], [2019.9, 2022.9], sources)
        D_sub = D_union[fdb.in_region(D_union, region)]
        # in the footprints' margins, beyond the DEMs' data, a blockmedian of the union can pool segments of both
        # regions; on the DEM's data (where the residuals are) the two reads agree
        r_one = fdb.compute_residuals(D_one, DEM)
        r_sub = fdb.compute_residuals(D_sub, DEM)
        assert r_sub.size == r_one.size > 0
        for field in ['r0', 'time', 'x', 'y']:
            assert np.allclose(np.sort(getattr(r_sub, field)), np.sort(getattr(r_one, field)))
