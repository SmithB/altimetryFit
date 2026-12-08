"""
Time conventions: every reader's decimal-year time is 2000 + UTC calendar seconds
since 2000-01-01 / (365.25 days), and apply_tides gives pyTMD that time as UTC
"""
import datetime
import numpy as np
import pytest
import pointCollection as pc
from altimetryFit import read_CS2_data as rc
from altimetryFit.read_ICESat2 import select_gIs_by_cycle

Y = 24*3600*365.25
# UTC instants and TAI - UTC at each
INSTANTS = [('2010-07-01T12:00:00', 34), ('2013-02-11T06:30:15.5', 35), ('2019-03-10T01:10:22.325196', 37)]


def utc_seconds_since_2000(utc):
    return (np.datetime64(utc) - np.datetime64('2000-01-01T00:00:00')) / np.timedelta64(1, 'us') / 1e6


def is2_time(utc):
    '''read_ICESat2's time for a UTC instant after 2016'''
    delta_time = (np.datetime64(utc) - np.datetime64('2018-01-01T00:00:00')) / np.timedelta64(1, 'us') / 1e6
    return delta_time/Y + 2018. + 0.5/365.25


@pytest.mark.parametrize('utc, tai_utc', INSTANTS)
def test_CS2_times(utc, tai_utc):
    expected = 2000. + utc_seconds_since_2000(utc)/Y
    time_20_ku = utc_seconds_since_2000(utc) + tai_utc
    delta_time = time_20_ku - rc.TAI2000_MINUS_DELTA_TIME
    assert rc.time_from_TAI2000(time_20_ku) == pytest.approx(expected, abs=1e-11)
    assert rc.time_from_delta_time(delta_time) == pytest.approx(expected, abs=1e-11)
    if utc > '2017':
        assert rc.time_from_delta_time(delta_time) == pytest.approx(is2_time(utc), abs=1e-11)
    # older CS2_proc tiles: time = 2000 + time_20_ku/yr (TAI-based), no delta_time
    D = rc.set_time(pc.data().from_dict({'time': np.array([2000. + time_20_ku/Y])}))
    assert D.time[0] == pytest.approx(expected, abs=1e-11)
    # newer tiles: time from delta_time, whatever their time field says
    D = rc.set_time(pc.data().from_dict({'time': np.array([0.]), 'delta_time': np.array([delta_time])}))
    assert D.time[0] == pytest.approx(expected, abs=1e-11)


def test_tide_time(monkeypatch):
    '''the time pyTMD computes the tides for is the time of the data'''
    pyTMD = pytest.importorskip('pyTMD')
    timescale = pytest.importorskip('timescale')
    from altimetryFit.apply_tides import apply_tides
    calls = []

    def fake_tide_elevations(x, y, delta_time, **kwargs):
        calls.append((np.array(delta_time), kwargs))
        return np.zeros_like(np.asarray(x, dtype=float))
    monkeypatch.setattr(pyTMD.compute, 'tide_elevations', fake_tide_elevations)
    utc = ['2019-03-10T01:10:22.325196', '2024-06-01T00:00:00']
    D = pc.data().from_dict({'x': np.zeros(2), 'y': np.zeros(2), 'z': np.zeros(2),
                             'time': np.array([is2_time(u) for u in utc])})
    mask = pc.grid.data().from_dict({'x': np.array([-1.e5, 1.e5]), 'y': np.array([-1.e5, 1.e5]),
                                     'z': np.ones((2, 2))})
    apply_tides(D, [0, 0], 1.e5, tide_mask_data=mask, tide_model='CATS2008', crs=3031)
    delta_time, kwargs = calls[0]
    ts = timescale.from_deltatime(delta_time, epoch=kwargs['epoch'], standard=kwargs['standard'])
    MJD = np.array([(np.datetime64(u) - np.datetime64('1858-11-17T00:00:00')) / np.timedelta64(1, 'us') / 86400e6
                    for u in utc])
    assert np.all(np.abs(ts.MJD - MJD)*86400 < 1e-3)


def test_select_gIs_by_cycle_half_day():
    '''a time range that starts 6 h before cycle 3 starts (2019-03-29) includes cycle 2'''
    t0 = 2000. + utc_seconds_since_2000('2019-03-28T18:00:00')/Y
    t1 = 2000. + utc_seconds_since_2000('2019-05-01T00:00:00')/Y
    files = [f'/IS2/cycle_{c:02d}/GeoIndex.h5' for c in [1, 2, 3, 4]]
    select_gIs_by_cycle(files, [t0, t1])
    assert files == ['/IS2/cycle_02/GeoIndex.h5', '/IS2/cycle_03/GeoIndex.h5']
