'''
fit_DEM_bias: the model (jitter, stripe, plane, dh/dt by block), its solution with three-sigma editing, the
ocean/floating classification with tide corrections on both sides, the skipping of floating-only DEMs, and
the union reads of several DEMs (fit_DEMs), on synthetic data
'''
import importlib

import numpy as np
import pytest
import pointCollection as pc

# the module, not the function that altimetryFit/__init__ exports under the same name
fdb = importlib.import_module('altimetryFit.fit_DEM_bias')

T_DEM = 2021.0
# a strip running north-south (along-track = y), 10 km wide and 40 km long
X0, Y0 = -1.2e6, 3.1e5
XFORM = {'origin': np.array([X0, Y0]), 'basis_vectors': np.array([[0., 1.], [1., 0.]])}
PLANE = {'x_slope': 0.03, 'y_slope': -0.01, 'offset': 2.5}


def _jitter(y_atc):
    return 0.8*np.sin(2*np.pi*y_atc/12000.)


def _DEM(z0=1000.):
    x = X0 + np.arange(-5000., 5001., 32.)
    y = Y0 + np.arange(-20000., 20001., 32.)
    return pc.grid.data().from_dict({'x': x, 'y': y, 'z': np.zeros((y.size, x.size)) + z0})


def _data(rng, rates=None, n_tracks=60, noise=0.1, n_out=50):
    '''IS2-like data over the DEM: z = DEM + plane + jitter + rate*(t - T_DEM) + noise, with outliers'''
    x, y, t = [], [], []
    for k in range(n_tracks):
        xt = X0 + rng.uniform(-4800., 4800.)
        yt = Y0 + np.arange(-19900., 19900., 100.)
        x.append(xt + 0*yt)
        y.append(yt)
        t.append(T_DEM + rng.uniform(-1.4, 1.4) + 0*yt)
    x, y, t = map(np.concatenate, (x, y, t))
    dx, dy = (x - X0)/1000., (y - Y0)/1000.
    dz = PLANE['x_slope']*dx + PLANE['y_slope']*dy + PLANE['offset'] + _jitter(y - Y0)
    if rates is not None:
        by = np.floor(y/2.e4).astype(int)
        dz += np.array([rates.get(b, 0.) for b in by])*(t - T_DEM)
    z = 1000. + dz + rng.normal(0, noise, x.size)
    out = rng.choice(x.size, n_out, replace=False)
    z[out] += rng.choice([-1, 1], n_out)*rng.uniform(10, 40, n_out)
    D = pc.data().from_dict({'x': x, 'y': y, 'time': t, 'z': z, 'sigma': np.zeros_like(x) + 0.05,
                             'sigma_corr': np.zeros_like(x) + 0.03, 'floating': np.zeros_like(x)})
    return D, out


def _info(DEM):
    return {'DEM_file': 'synthetic.tif', 'DEM': DEM, 'DEM_sigma': None, 'DEM_time': T_DEM, 'xform': XFORM}


def test_fit_recovers_the_plane_jitter_and_rates():
    rng = np.random.default_rng(1)
    by = np.unique(np.floor((Y0 + np.arange(-19900., 19900., 100.))/2.e4).astype(int))
    rates = {b: r for b, r in zip(by, [-0.5, 1.5, 0.3])}
    D, out = _data(rng, rates=rates)
    res = fdb.fit_one_DEM(D, _info(_DEM()), {'res': 500., 'expected_rms_bias': 5., 'expected_rms_grad': 2.5e-3},
                          {'res': 500., 'expected_rms_bias': 1., 'expected_rms_grad': 2.e-4}, sigma_corr=0.1)
    assert res['status'] == 'fit'
    # the plane and the jitter trade a constant and a slope along track: compare their sum.  The data are
    # DEM + PLANE + jitter, so the DEM's bias (DEM - surface) is -(PLANE + jitter)
    Dr = res['data']
    true = (PLANE['x_slope']*(Dr.x - X0)/1000. + PLANE['y_slope']*(Dr.y - Y0)/1000. + PLANE['offset']
            + _jitter(Dr.y - Y0))
    assert np.sqrt(np.mean((Dr.bias_plane + Dr.bias_jitter + Dr.bias_stripe + true)**2)) < 0.1
    fit_rates = {(r['bx'], r['by']): r['dh_dt'] for r in res['rates']}
    for b, rate in rates.items():
        assert abs(fit_rates[(int(np.floor(X0/2.e4)), b)] - rate) < 0.1
    # 50 outliers, and the three-sigma tails of the noise
    assert Dr.size - 50 - 0.005*Dr.size <= res['stats']['N_data'] <= Dr.size - 50
    assert res['stats']['R'] < 0.15
    assert set(res['bias_grids']) == {'sensor_0_jitter_x_atc', 'sensor_0_stripe_y_atc'}


def test_bias_sign(tmp_path):
    '''a DEM 3 m above ICESat-2 has a bias of +3 m (DEM - surface, altimetryFit's sign), noted in the h5'''
    rng = np.random.default_rng(6)
    D, _ = _data(rng, n_out=0)
    D.z = 1000. - 3. + rng.normal(0, 0.05, D.size)
    res = fdb.fit_one_DEM(D, _info(_DEM()), dict(fdb.DEFAULT_JITTER_PARAMS), dict(fdb.DEFAULT_STRIPE_PARAMS),
                          sigma_corr=0.1)
    Dr = res['data']
    bias = Dr.bias_plane + Dr.bias_jitter + Dr.bias_stripe
    assert abs(np.mean(bias) - 3.) < 0.02 and np.std(bias) < 0.05
    assert np.allclose(Dr.r, Dr.r0 + bias - Dr.dz_rate)
    # the h5 grids hold the same sign, and say so
    out_file = str(tmp_path / 'bias.h5')
    summary = fdb.summary_for_result(res)
    fdb.write_output(out_file, 'synthetic.tif', res['bias_grids'], summary)
    import h5py
    from altimetryFit.eval_model import read_DEM_biases, eval_DEM_biases
    with h5py.File(out_file, 'r') as h5f:
        assert 'DEM - surface' in h5f['jitter_bias'].attrs['sign_convention']
    _, _, models, _ = read_DEM_biases(out_file)
    E = pc.data().from_dict({'x': Dr.x, 'y': Dr.y, 'sensor': np.zeros(Dr.size)})
    eval_DEM_biases(E, models)
    assert np.allclose(E.jitter_bias + E.stripe_bias + Dr.bias_plane, bias, atol=1.e-6)
    assert 'DEM - surface' in summary['sign_convention']


def test_outliers_are_edited():
    rng = np.random.default_rng(2)
    D, out = _data(rng, n_out=200)
    z_out = D.z[out].copy()
    res = fdb.fit_one_DEM(D, _info(_DEM()), dict(fdb.DEFAULT_JITTER_PARAMS), dict(fdb.DEFAULT_STRIPE_PARAMS),
                          sigma_corr=0.1)
    Dr = res['data']
    # match the outliers by elevation (compute_residuals keeps them: |r0| < 50 m)
    is_out = np.isin(Dr.z, z_out)
    assert is_out.sum() == 200
    assert not np.any(Dr.valid[is_out] > 0)
    assert np.mean(Dr.valid[~is_out] > 0) > 0.99


def test_rate_columns_need_enough_data_and_time():
    D = pc.data().from_dict({'x': np.r_[np.zeros(20) + 100., np.zeros(20) + 3.e4, np.zeros(5) + 5.e4],
                             'y': np.zeros(45) + 100.,
                             'time': np.r_[T_DEM + np.linspace(-1, 1, 20), np.zeros(20) + T_DEM + 0.1,
                                           T_DEM + np.linspace(-1, 1, 5)]})
    G, blocks = fdb.rate_columns(D, T_DEM, block_size=2.e4, min_points=10, min_span=0.25)
    # the second block's data are all on one day, the third's too few
    assert blocks == [(0, 0)]
    assert G.shape == (45, 1)
    assert np.allclose(G.toarray()[:20, 0], np.linspace(-1, 1, 20))
    assert fdb.rate_columns(D, T_DEM, block_size=0)[0].shape == (45, 0)


class _FakeMask(fdb.ClassMask):
    '''west of X0 - 2 km: grounded (2); X0 - 2 km to X0 + 3 km: floating (3); east of X0 + 3 km: ocean (0)'''
    def __init__(self, x_float=X0 - 2000., x_ocean=X0 + 3000.):
        super().__init__('fake.tif')
        self.x_float, self.x_ocean = x_float, x_ocean

    def read(self, XR, YR):
        x = np.arange(XR[0] - 2000., XR[1] + 2000., 100.)
        y = np.arange(YR[0] - 2000., YR[1] + 2000., 100.)
        z = np.zeros((y.size, x.size)) + 2
        z[:, x >= self.x_float] = 3
        z[:, x >= self.x_ocean] = 0
        return pc.grid.data().from_dict({'x': x, 'y': y, 'z': z})


def _fake_tide(x, y, t, tide_args, hemisphere=1):
    '''a tide that depends on time and position'''
    return 0.5*np.sin(2*np.pi*np.asarray(t)*700.) + 1.e-5*(np.asarray(x) - X0)


def test_classify_and_tides_on_both_sides(monkeypatch):
    monkeypatch.setattr(fdb, 'tide_correction', _fake_tide)
    rng = np.random.default_rng(3)
    D, _ = _data(rng, n_out=0, noise=0.)
    z_orig = D.z.copy()
    tide_args = {'tide_model': 'fake'}
    D1 = fdb.classify_and_correct(D.copy(), _FakeMask(), tide_args=tide_args)
    # ocean points are gone, floating points flagged and corrected at their own times
    assert np.all(D1.x < X0 + 3000.)
    fl = D1.x >= X0 - 2000.
    assert np.all(D1.floating[fl] == 1) and np.all(D1.floating[~fl] == 0)
    i1 = np.flatnonzero(np.isin(D.x, D1.x) & (D.x < X0 + 3000.))
    assert np.allclose(D1.z, z_orig[i1] - _fake_tide(D1.x, D1.y, D1.time, None)*fl)
    # the DEM's tide is evaluated at the DEM's time, so the residual sees the difference of the tides
    DEM = _DEM()
    res = fdb.fit_one_DEM(D1.copy(), _info(DEM), dict(fdb.DEFAULT_JITTER_PARAMS), dict(fdb.DEFAULT_STRIPE_PARAMS),
                          sigma_corr=0.1, tide_args=tide_args)
    Dr = res['data']
    fl = Dr.floating > 0
    assert np.allclose(Dr.tide_DEM[fl], _fake_tide(Dr.x[fl], Dr.y[fl], T_DEM, None))
    assert np.all(Dr.tide_DEM[~fl] == 0)
    assert np.allclose(Dr.r0, Dr.z - (1000. - Dr.tide_DEM))
    # without a tide model, floating data are not used
    D2 = fdb.classify_and_correct(D.copy(), _FakeMask(), tide_args=None)
    assert np.all(D2.x < X0 - 2000.)


def test_tide_outside_the_adjustment_grid(monkeypatch, tmp_path):
    '''
    Floating points beyond the tide-adjustment grid (as South Georgia is beyond the Antarctic grid) get the
    unadjusted tide; apply_tides's read of the grid where it has no nodes raised an IndexError.
    '''
    at = importlib.import_module('altimetryFit.apply_tides')
    adj_file = str(tmp_path / 'adj.h5')
    xg, yg = np.arange(0., 10001., 200.), np.arange(0., 10001., 200.)
    pc.grid.data().from_dict({'x': xg, 'y': yg, 'tide_adj_scale': np.full((yg.size, xg.size), 0.5)}).to_h5(adj_file)

    def fake_apply_tides(D, xy0, W, tide_adjustment=False, tide_adjustment_file=None, **kwargs):
        tide = np.ones(D.size)
        if tide_adjustment:
            # the read apply_tides makes
            G = pc.grid.data().from_file(tide_adjustment_file, file_format='h5',
                                         field_mapping=dict(z='tide_adj_scale'),
                                         bounds=[np.array([-0.6, 0.6])*W + xy0[0], np.array([-0.6, 0.6])*W + xy0[1]])
            tide *= G.interp(D.x, D.y)
        D.z -= tide
        return D
    monkeypatch.setattr(at, 'apply_tides', fake_apply_tides)
    args = {'tide_model': 'fake', 'tide_adjustment_file': adj_file}
    off = np.array([50000., 52000.]), np.array([90000., 91000.])
    on = np.array([3000., 4000.]), np.array([5000., 6000.])
    # all off the grid, with a scalar time (as for the DEM's tide)
    assert np.allclose(fdb.tide_correction(*off, 2021.0, args), 1.)
    assert np.allclose(fdb.tide_correction(*on, 2021.0, args), 0.5)
    x, y = np.r_[on[0], off[0]], np.r_[on[1], off[1]]
    assert np.allclose(fdb.tide_correction(x, y, np.full(4, 2021.0), args), [0.5, 0.5, 1., 1.])


def test_surface_fractions():
    DEM = _DEM()
    f = fdb.DEM_surface_fractions(DEM, _FakeMask())
    # 3 km of 10 km grounded, 5 floating, 2 ocean
    assert abs(f['grounded'] - 0.3) < 0.02 and abs(f['floating'] - 0.5) < 0.02 and abs(f['ocean'] - 0.2) < 0.02
    assert fdb.DEM_surface_fractions(DEM, None)['grounded'] == 1.


def test_union_footprint():
    a = pc.grid.data().from_dict({'x': np.arange(3)*1000. + 500., 'y': np.arange(2)*1000. + 500.,
                                  'z': np.array([[1., 0, 1], [0, 0, 1]])})
    b = pc.grid.data().from_dict({'x': np.arange(2)*1000. + 2500., 'y': np.arange(3)*1000. + 1500.,
                                  'z': np.ones((3, 2))})
    u = fdb.union_footprint([a, b])
    assert np.allclose(u.x, np.arange(4)*1000. + 500.) and np.allclose(u.y, np.arange(4)*1000. + 500.)
    xg, yg = np.meshgrid(u.x, u.y)
    from altimetryFit.read_ICESat2 import in_footprint
    expected = in_footprint(a, xg.ravel(), yg.ravel()) | in_footprint(b, xg.ravel(), yg.ravel())
    assert np.array_equal(u.z.ravel() > 0, expected)


def test_floating_only_DEMs_are_not_fit(monkeypatch, tmp_path):
    '''fit_DEMs skips a DEM with less than min_grounded_fraction grounded, and reads nothing for it'''
    DEM = _DEM()
    DEM_file = str(tmp_path / 'SETSM_s2s041_WV01_20210101_1020010000000000_1020010000000001_32m_lsf_seg1_dem.tif')
    DEM.to_geotif(DEM_file, srs_epsg=3031)
    monkeypatch.setattr(fdb, 'get_ATC_xform', lambda *a, **k: (XFORM, None))
    monkeypatch.setattr(fdb, 'DEM_acquisition_time', lambda *a, **k: (T_DEM, None, 'test'))

    def no_read(*args, **kwargs):
        raise AssertionError('no read expected')
    monkeypatch.setattr(fdb, 'read_ICESat2_for_regions', no_read)
    all_floating = _FakeMask(x_float=X0 - 1.e5, x_ocean=X0 + 1.e5)
    res = fdb.fit_DEMs([DEM_file], ([], None), mask=all_floating)
    assert res[0]['status'] == 'floating_only'
    assert res[0]['key'] == 'SETSM_s2s041_WV01_20210101_1020010000000000_1020010000000001_2m_lsf_seg1_dem.tif'
    # 30% grounded: fit (the read is attempted)
    with pytest.raises(AssertionError, match='no read expected'):
        fdb.fit_DEMs([DEM_file], ([], None), mask=_FakeMask())


def test_fit_DEMs_shares_one_read(monkeypatch, tmp_path):
    '''two DEMs, one read over the union of their regions and times; each fit sees only its own data'''
    rng = np.random.default_rng(4)
    files, regions = [], {}
    for k, t in enumerate([T_DEM, T_DEM + 1.]):
        DEM = _DEM()
        DEM.x = DEM.x + k*6000.
        f = str(tmp_path / f'SETSM_s2s041_WV01_2021010{k}_1020010000000000_1020010000000001_32m_lsf_seg1_dem.tif')
        DEM.to_geotif(f, srs_epsg=3031)
        files.append(f)
        regions[f] = t
    monkeypatch.setattr(fdb, 'get_ATC_xform', lambda *a, **k: (XFORM, None))
    monkeypatch.setattr(fdb, 'DEM_acquisition_time', lambda f, **k: (regions[f], None, 'test'))
    D, _ = _data(rng, n_out=0, n_tracks=100)
    D.x = D.x + rng.uniform(0, 6000., D.size)
    D.time = D.time + rng.uniform(0, 1., D.size)
    calls = []

    def fake_read(region_list, t_range, sources, **kwargs):
        calls.append((len(region_list), t_range))
        return D.copy()
    monkeypatch.setattr(fdb, 'read_ICESat2_for_regions', fake_read)
    res = fdb.fit_DEMs(files, ([], None), max_dt=1.5)
    assert len(calls) == 1 and calls[0][0] == 2
    assert np.allclose(calls[0][1], [T_DEM - 1.5, T_DEM + 2.5])
    for r, f in zip(res, files):
        assert r['status'] == 'fit', r['message']
        Dr = r['data']
        assert np.all(np.abs(Dr.time - regions[f]) <= 1.5)
        DEM = fdb.read_DEM(f)[0]
        assert np.all((Dr.x >= DEM.x[0]) & (Dr.x <= DEM.x[-1]))
