'''
read_ICESat2's track handling (since 2026-12-18 on whole arrays, sorted by track): each helper against the
per-track functions it replaces (pointCollection.reconstruct_ATL06_tracks, segDifferenceFilter,
pointCollection.pt_blockmedian, np.nanmedian)
'''
import importlib
import warnings

import numpy as np
import pointCollection as pc

# the module, not the function that altimetryFit/__init__ exports under the same name
r2 = importlib.import_module('altimetryFit.read_ICESat2')


def _segments(seed=0, n_tracks=40):
    '''shuffled segments of tracks of 1 to 300 20-m segments, some short, with NaN heights and slopes'''
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(n_tracks):
        n = [1, 2, 3][k] if k < 3 else int(rng.integers(4, 300))
        x_atc = 1.e7 + rng.uniform(0, 2.e4) + 20.*np.arange(n)
        h = 500. + np.cumsum(rng.normal(0, 0.3, n)) + rng.normal(0, 1, n)*(rng.random(n) < 0.05)*5
        dhdx = rng.normal(0, 0.01, n)
        h[rng.random(n) < 0.03] = np.nan
        dhdx[rng.random(n) < 0.03] = np.nan
        parts.append(dict(cycle_number=np.full(n, rng.integers(10, 13)), rgt=np.full(n, rng.integers(1, 1388)),
                          BP=np.full(n, rng.integers(1, 4)), LR=np.full(n, rng.integers(0, 2)),
                          delta_time=1.e8 + rng.uniform(0, 1.e7) + x_atc/7000., x_atc=x_atc, h_li=h,
                          dh_fit_dx=dhdx, dh_fit_dy=rng.normal(0, 0.02, n)))
    cols = {f: np.concatenate([p[f] for p in parts]).astype(float) for f in parts[0]}
    perm = rng.permutation(cols['h_li'].size)
    return pc.data().from_dict({f: v[perm] for f, v in cols.items()})


def _per_track(D):
    '''the old track list (two parts that drew the same track key are one track)'''
    return pc.reconstruct_ATL06_tracks(D)


def test_track_order_matches_reconstruct():
    D = _segments()
    order, track = r2.ATL06_track_order(D)
    tracks = _per_track(D)
    S = D[order]
    assert track[0] == 0 and np.all(np.diff(track) >= 0) and track[-1] + 1 == len(tracks)
    for k, T in enumerate(tracks):
        for f in D.fields:
            assert np.array_equal(getattr(S, f)[track == k], getattr(T, f), equal_nan=True), (k, f)
    # with an index: the order of the indexed segments
    index = np.flatnonzero(D.h_li > 500.)
    order_i, track_i = r2.ATL06_track_order(D, index=index)
    tracks_i = _per_track(D[index])
    assert track_i[-1] + 1 == len(tracks_i)
    for k, T in enumerate(tracks_i):
        assert np.array_equal(D.delta_time[index[order_i]][track_i == k], T.delta_time)


def test_track_seg_difference_matches_segDifferenceFilter():
    D = _segments(1)
    order, track = r2.ATL06_track_order(D)
    S = D[order]
    seg_diff, short = r2.track_seg_difference(S.h_li, S.dh_fit_dx, track)
    for tol in (0.5, 2., 4.):
        valid = short | (seg_diff < tol)
        for k, T in enumerate(_per_track(D)):
            ref = r2.segDifferenceFilter(T, tol=tol, setValid=False, toNaN=False)
            assert np.array_equal(valid[track == k], ref), (tol, k)
    assert np.any(short) and np.any(~short)


def test_track_blockmedian_index_matches_pt_blockmedian():
    D = _segments(2)
    order, track = r2.ATL06_track_order(D)
    S = D[order]
    starts = np.flatnonzero(np.r_[True, np.diff(track) > 0])
    for scale in (100., 350.):
        i0, i1 = r2.track_blockmedian_index(S.x_atc, S.h_li, track, scale)
        assert np.all(np.diff(track[i0]) >= 0)
        for k, T in enumerate(_per_track(D)):
            if not np.any(np.isfinite(T.h_li)):
                continue
            ref = pc.pt_blockmedian(T.x_atc, np.zeros_like(T.h_li), T.h_li, scale, return_index=True)[3]
            mine = np.c_[i0[track[i0] == k], i1[track[i1] == k]] - starts[k]
            assert np.array_equal(mine, ref), (scale, k)


def test_track_blockmedian_index_equal_heights():
    '''equal heights in a bin are taken in their (time) order'''
    x_atc = np.array([0., 20., 40., 60., 80., 120.])
    z = np.array([1., 2., 2., 3., 2., 5.])
    i0, i1 = r2.track_blockmedian_index(x_atc, z, np.zeros(6, dtype=int), 100.)
    # bin 0: heights 1, 2, 2, 3, 2 (indices 0-4); sorted 1, 2(1), 2(2), 2(4), 3: the median is index 2
    assert np.array_equal(i0, [2, 5]) and np.array_equal(i1, [2, 5])


def test_track_nanmedian():
    rng = np.random.default_rng(3)
    track = np.sort(rng.integers(0, 30, 3000))
    vals = rng.normal(size=track.size)
    vals[rng.random(track.size) < 0.2] = np.nan
    vals[track == 7] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = [np.nanmedian(vals[track == k]) if np.any(track == k) else np.nan for k in range(32)]
    assert np.array_equal(r2.track_nanmedian(vals, track, 32), ref, equal_nan=True)


def test_value_codes():
    codes, n = r2._value_codes(np.array([5., 3., 4., 3.]))
    assert np.array_equal(codes, [2, 0, 1, 0]) and n == 3
    # not integers, or spread out: ranks
    codes, n = r2._value_codes(np.array([0.5, 1.e9, -2., 0.5]))
    assert np.array_equal(codes, [1, 2, 0, 1]) and n == 3
