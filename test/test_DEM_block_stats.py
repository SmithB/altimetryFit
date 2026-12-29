"""
DEM block statistics (altimetryFit.DEM_block_stats): the three-sigma-edited
fit of the ICESat-2 minus DEM misfit in one block, the GeoJSON / GeoParquet
round trip, and the screen that removes DEM data in bad blocks
"""
import numpy as np
import pytest
import pointCollection as pc
from altimetryFit import DEM_block_stats as dbs

DEM32 = 'SETSM_s2s041_WV01_20200101_1020010000000000_1020010000000001_32m_lsf_seg1_dem_filt.tif'
DEM16 = 'SETSM_s2s041_WV01_20200101_1020010000000000_1020010000000001_16m_lsf_seg1_dem_filt.tif'
OTHER = 'SETSM_s2s041_WV01_20200102_1020010000000002_1020010000000003_32m_lsf_seg1_dem_filt.tif'


def test_block_fit_recovers_offset_and_rate():
    rng = np.random.default_rng(1)
    t = 2020 + rng.uniform(-1, 1, 5000)
    r = 1.5 - 0.3*(t - 2020) + rng.normal(0, 0.2, t.size)
    out = dbs.block_fit(r, t, 2020.)
    assert out['delta_h'] == pytest.approx(1.5, abs=0.02)
    assert out['dh_dt'] == pytest.approx(-0.3, abs=0.02)
    assert out['RDE_0'] == pytest.approx(0.2, abs=0.02)
    # a normal sample has about 0.3% outside three sigma
    assert out['N_points_edited'] < 0.01*t.size
    assert out['N_points'] == t.size


def test_block_fit_blunders():
    """A blunder covering 30% of the points is edited from the fit but shows in the RDE"""
    rng = np.random.default_rng(2)
    t = 2020 + rng.uniform(-1, 1, 4000)
    r = rng.normal(0, 0.2, t.size)
    r[:1200] += 50
    out = dbs.block_fit(r, t, 2020.)
    assert out['delta_h'] == pytest.approx(0, abs=0.03)
    assert out['N_points_edited'] >= 1200
    assert out['sigma_kept'] < 0.3
    assert out['RDE_0'] > 10


def test_block_fit_one_time():
    """Data from one short period: no rate, the offset is the mean misfit"""
    rng = np.random.default_rng(3)
    t = 2020.5 + rng.uniform(0, 0.05, 500)
    r = 2 + rng.normal(0, 0.1, t.size)
    out = dbs.block_fit(r, t, 2020.)
    assert np.isnan(out['dh_dt'])
    assert out['delta_h'] == pytest.approx(2, abs=0.02)


def test_block_fit_few_points():
    out = dbs.block_fit(np.ones(5), 2020 + np.arange(5)/10, 2020.)
    assert out['N_points'] == 5
    assert np.isnan(out['RDE_0'])


def _rows():
    """Two blocks of DEM32: one bad (large RDE), one good; plus a block with too few points"""
    base = {'DEM_area_km2': 100., 'delta_h': 0., 'dh_dt': 0., 'sigma_kept': 0.2, 't_span': 1.5, 'N_days': 10}
    return [{**base, 'xmin': 0., 'ymin': -20000., 'xmax': 20000., 'ymax': 0.,
             'N_points': 1000, 'N_points_edited': 300, 'RDE_0': 5.},
            {**base, 'xmin': 20000., 'ymin': -20000., 'xmax': 40000., 'ymax': 0.,
             'N_points': 1000, 'N_points_edited': 5, 'RDE_0': 0.3},
            {**base, 'xmin': 40000., 'ymin': -20000., 'xmax': 60000., 'ymax': 0.,
             'N_points': 10, 'N_points_edited': 5, 'RDE_0': 8.}]


@pytest.fixture
def block_table(tmp_path):
    info = {'DEM': DEM32, 't_DEM': 2020.0, 't_DEM_source': 'meta', 'EPSG': '3031',
            'block_size': 20000., 'dt_max': 1.}
    dbs.write_geojson(_rows(), info, str(tmp_path / ('a' + dbs.SUFFIX)))
    # a DEM without blocks: recorded, contributes no rows
    dbs.write_geojson([], {**info, 'DEM': OTHER}, str(tmp_path / ('b' + dbs.SUFFIX)))
    out_file = str(tmp_path / 'DEM_block_stats.parquet')
    gdf = dbs.collect(sorted(map(str, tmp_path.glob('*' + dbs.SUFFIX))), out_file=out_file)
    return out_file, gdf


def test_collect(block_table):
    out_file, gdf = block_table
    assert len(gdf) == 3
    assert gdf.crs.to_epsg() == 3031
    assert set(gdf.DEM_2m) == {'SETSM_s2s041_WV01_20200101_1020010000000000_1020010000000001_2m_lsf_seg1_dem.tif'}
    assert gdf.geometry.iloc[0].bounds == (0., -20000., 20000., 0.)


@pytest.mark.parametrize('kwargs, bad_x', [({'RDE_max': 1.}, [10000.]),
                                           ({'f_edited_max': 0.2}, [10000.]),
                                           ({'RDE_max': 10.}, []),
                                           ({'RDE_max': 1., 'N_min': 5}, [10000., 50000.])])
def test_screen(block_table, kwargs, bad_x):
    out_file, _ = block_table
    screen = dbs.DEMBlockScreen(out_file, RDE_field='RDE_0', VERBOSE=False, **kwargs)
    x = np.array([10000., 30000., 50000., 70000., 10000.])
    y = np.array([-10000., -10000., -10000., -10000., 10000.])
    keep = screen.keep('/some/dir/' + DEM32, x, y)
    expected = ~(np.isin(x, bad_x) & (y < 0))
    assert np.array_equal(keep, expected)
    # the same DEM at another resolution is matched by its 2-m name
    assert np.array_equal(screen.keep(DEM16, x, y), expected)
    # other DEMs are untouched
    assert np.all(screen.keep(OTHER, x, y))


def test_screen_apply(block_table):
    out_file, _ = block_table
    screen = dbs.DEMBlockScreen(out_file, RDE_field='RDE_0', RDE_max=1., VERBOSE=False)
    D = pc.data().from_dict({'x': np.array([10000., 30000., 15000.]), 'y': np.array([-5000., -5000., -15000.]),
                             'z': np.zeros(3)})
    D.filename = '/some/dir/' + DEM32
    E = pc.data().from_dict({'x': np.array([10000.]), 'y': np.array([-5000.]), 'z': np.zeros(1)})
    E.filename = '/some/dir/' + OTHER
    out = screen.apply([D, E])
    assert len(out) == 2
    assert np.array_equal(out[0].x, [30000.])
    assert out[1].size == 1
    assert screen.removed == {DEM32: 2}


def test_DEM_EPSG_local_cs(tmp_path):
    # some ArcticDEM strips carry a LOCAL_CS that gdal cannot identify
    from osgeo import gdal
    gdal.UseExceptions()
    wkt = ('LOCAL_CS["WGS 84 / NSIDC Sea Ice Polar Stereographic North",UNIT["metre",1,'
           'AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH]]')
    files = {}
    for name, proj in [('local', wkt), ('epsg', 'EPSG:3031')]:
        files[name] = str(tmp_path / f'{name}.tif')
        ds = gdal.GetDriverByName('GTiff').Create(files[name], 4, 4, 1, gdal.GDT_Float32)
        ds.SetGeoTransform([0, 32, 0, 0, 0, -32])
        if proj.startswith('EPSG'):
            from osgeo import osr
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(3031)
            proj = srs.ExportToWkt()
        ds.SetProjection(proj)
        ds = None
    assert dbs.DEM_EPSG(files['local']) == '3413'
    assert dbs.DEM_EPSG(files['epsg']) == '3031'


def test_block_fit_date_edited_away():
    # two dates; the second is a blunder that the editing removes entirely, so
    # the rate cannot be fit to the data that remain
    rng = np.random.default_rng(3)
    t = np.r_[2020.5 + rng.uniform(0, 1e-5, 200), 2022.2 + rng.uniform(0, 1e-5, 20)]
    r = np.r_[1. + 0.2*rng.standard_normal(200), 50 + 0.2*rng.standard_normal(20)]
    out = dbs.block_fit(r, t, 2021.)
    assert 20 <= out['N_points_edited'] <= 23
    assert np.isnan(out['dh_dt'])
    assert abs(out['delta_h'] - 1) < 0.1


def test_screen_relative(tmp_path):
    # block A (x 0-20 km): three DEMs at 0.3 m, the target at 2 m; block B (20-40 km):
    # every DEM at 2 m (rough terrain); block C (40-60 km): the target and a same-date
    # partner at 2 m, one other DEM at 0.3 m
    base = {'DEM_area_km2': 100., 'delta_h': 0., 'dh_dt': 0., 'sigma_kept': 0.2, 't_span': 1.5,
            'N_days': 10, 'N_points': 1000, 'N_points_edited': 5, 'ymin': -20000., 'ymax': 0.}

    def name(date, cat='1020010000000000'):
        return f'SETSM_s2s041_WV01_{date}_{cat}_1020010000000001_32m_lsf_seg1_dem_filt.tif'
    target, partner = name('20200101'), name('20200101', '1030010000000000')
    others = [name(d) for d in ['20200301', '20200501', '20200701']]
    tables = {target: [(0, 2.), (20000, 2.), (40000, 2.)], partner: [(40000, 2.)],
              others[0]: [(0, 0.3), (20000, 2.1), (40000, 0.3)], others[1]: [(0, 0.3), (20000, 1.9)],
              others[2]: [(0, 0.35), (20000, 2.0)]}
    for ii, (DEM, blocks) in enumerate(tables.items()):
        rows = [{**base, 'xmin': float(x), 'xmax': x + 20000., 'RDE_0': R} for x, R in blocks]
        info = {'DEM': DEM, 't_DEM': 2020.0, 't_DEM_source': 'meta', 'EPSG': '3031',
                'block_size': 20000., 'dt_max': 1.}
        dbs.write_geojson(rows, info, str(tmp_path / (f'{ii}' + dbs.SUFFIX)))
    out_file = str(tmp_path / 'DEM_block_stats.parquet')
    dbs.collect(sorted(map(str, tmp_path.glob('*' + dbs.SUFFIX))), out_file=out_file)
    x, y = np.array([10000., 30000., 50000.]), np.array([-10000.]*3)
    screen = dbs.DEMBlockScreen(out_file, RDE_field='RDE_0', RDE_rel_max=3., rel_N_others=2, VERBOSE=False)
    # block A: bad (2 > 3 x 0.3); block B: as rough as the others; block C: one other DEM
    # from another date, too few
    assert np.array_equal(screen.keep(target, x, y), [False, True, True])
    assert np.all(screen.keep(others[1], x, y))
    screen = dbs.DEMBlockScreen(out_file, RDE_field='RDE_0', RDE_rel_max=3., rel_N_others=1, VERBOSE=False)
    assert np.array_equal(screen.keep(target, x, y), [False, True, False])
    # the bounds limit the blocks read
    screen = dbs.DEMBlockScreen(out_file, RDE_field='RDE_0', RDE_rel_max=3., rel_N_others=2, bounds=[[20000, 60000], [-20000, 0]],
                                VERBOSE=False)
    assert np.all(screen.keep(target, x, y))


def test_collect_renames_old_RDE(tmp_path):
    """GeoJSON files written before RDE_0 was named so: their RDE is collected as RDE_0"""
    info = {'DEM': DEM32, 't_DEM': 2020.0, 't_DEM_source': 'meta', 'EPSG': '3031', 'block_size': 20000., 'dt_max': 1.}
    rows = _rows()
    for row in rows:
        row['RDE'] = row.pop('RDE_0')
    dbs.write_geojson(rows, info, str(tmp_path / ('old' + dbs.SUFFIX)))
    gdf = dbs.collect([str(tmp_path / ('old' + dbs.SUFFIX))])
    assert 'RDE' not in gdf.columns and list(gdf.RDE_0) == [5., 0.3, 8.]


def test_screen_RDE_field_and_key(tmp_path, block_table):
    out_file, _ = block_table
    # a DEM_block_stats table has no after-fit RDE: the default field is an error, with the choices
    with pytest.raises(ValueError, match="RDE_0"):
        dbs.DEMBlockScreen(out_file, RDE_max=1., VERBOSE=False)
    # a table with a key column (as fit_DEM_bias's) is matched by its key, not by its DEM column
    import pandas as pd
    df = pd.DataFrame({'key': [dbs.get_2m_filename(DEM32)]*2, 'DEM': ['renamed_copy.tif']*2,
                       'xmin': [0., 20000.], 'ymin': [-20000.]*2, 'xmax': [20000., 40000.], 'ymax': [0.]*2,
                       'N_points': [1000]*2, 'N_points_edited': [0]*2, 'RDE': [3., 0.2], 'RDE_0': [0.2, 0.2]})
    table = str(tmp_path / 'blocks.parquet')
    df.to_parquet(table)
    x, y = np.array([10000., 30000.]), np.array([-10000., -10000.])
    screen = dbs.DEMBlockScreen(table, RDE_max=1., VERBOSE=False)
    assert np.array_equal(screen.keep(DEM16, x, y), [False, True])
    assert np.all(dbs.DEMBlockScreen(table, RDE_max=1., RDE_field='RDE_0', VERBOSE=False).keep(DEM16, x, y))
