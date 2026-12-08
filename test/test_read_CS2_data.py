"""
altimetryFit.read_CS2_data: correction-table choice, known bad orbits, optional
CS2_proc fields, and the sigma values assigned to POCA and swath data
"""
import h5py
import numpy as np
import pytest
import pointCollection as pc
from altimetryFit import read_CS2_data as rc


def _touch(path):
    path.write_bytes(b'')
    return str(path)


def test_lookup_tables_by_hemisphere(tmp_path):
    for name in rc.LOOKUP_TABLES[-1].values():
        _touch(tmp_path / name)
    files = rc.lookup_table_files(str(tmp_path), -1)
    assert files == {key: str(tmp_path / name) for key, name in rc.LOOKUP_TABLES[-1].items()}
    # no Greenland tables: an error, not the Antarctic ones
    with pytest.raises(FileNotFoundError):
        rc.lookup_table_files(str(tmp_path), 1)
    # explicit names override the defaults
    files = rc.lookup_table_files(str(tmp_path), 1, POCA_file=rc.LOOKUP_TABLES[-1]['POCA'],
                                  swath_file=rc.LOOKUP_TABLES[-1]['swath'])
    assert files['POCA'] == str(tmp_path / rc.LOOKUP_TABLES[-1]['POCA'])
    with pytest.raises(ValueError):
        rc.lookup_table_files(str(tmp_path), 0)


def test_known_bad_orbits():
    bad = rc.known_bad_orbits()
    assert bad.dtype.kind == 'i'
    assert 46018 in bad and 1498 in bad


@pytest.mark.parametrize('layout', ['bin/field', 'field/bin'])
def test_h5_has_field(tmp_path, layout):
    filename = str(tmp_path / 'tile.h5')
    with h5py.File(filename, 'w') as h5f:
        for field in ['x', 'abs_orbit']:
            path = f'0E_0N/{field}' if layout == 'bin/field' else f'{field}/0E_0N'
            h5f.create_dataset(path, data=np.arange(3.))
    assert rc._h5_has_field(filename, 'abs_orbit')
    assert not rc._h5_has_field(filename, 'ambiguity')
    assert not rc._h5_has_field(str(tmp_path / 'missing.h5'), 'x')


def _fake_points(n, swath=False, abs_orbit=None):
    D = {'x': np.arange(n, dtype=float), 'y': np.zeros(n), 'time': np.full(n, 2015.),
         'h': np.full(n, 1000.), 'power': np.full(n, 1e-15), 'coherence': np.full(n, 0.9)}
    if swath:
        D.update(block_count=np.full(n, 10), block_h_spread=np.full(n, 1.))
    if abs_orbit is not None:
        D['abs_orbit'] = np.asarray(abs_orbit, dtype=float)
    return pc.data().from_dict(D)


def test_sigma_corr_without_tables(monkeypatch):
    # swath data get sigma_corr without correction tables too (they used to get none)
    monkeypatch.setattr(rc, 'read_points', lambda xy0, W, kind, **kw: _fake_points(4, swath=(kind == 'swath')))
    D = rc.read_CS2_data(np.zeros(2), 1.e4, {'POCA': 'unused', 'swath': 'unused'})
    POCA, swath = D
    assert np.all(POCA.sigma_corr == rc.SIGMA_CORR['POCA']) and not np.any(POCA.swath)
    assert np.all(swath.sigma_corr == rc.SIGMA_CORR['swath']) and np.all(swath.swath)
    assert np.all(swath.sensor == POCA.sensor[0] + 1)


def test_bad_orbits_removed_only_with_abs_orbit(monkeypatch):
    bad = int(rc.known_bad_orbits()[0])
    monkeypatch.setattr(rc, 'read_points',
                        lambda xy0, W, kind, **kw: _fake_points(3, abs_orbit=[bad, bad + 1, bad + 2]))
    D = rc.read_CS2_data(np.zeros(2), 1.e4, {'POCA': 'unused'})
    assert D[0].size == 2 and bad not in D[0].abs_orbit
    # older CS2_proc output (no abs_orbit): nothing is removed, no orbit is invented
    monkeypatch.setattr(rc, 'read_points', lambda xy0, W, kind, **kw: _fake_points(3))
    D = rc.read_CS2_data(np.zeros(2), 1.e4, {'POCA': 'unused'})
    assert D[0].size == 3 and 'abs_orbit' not in D[0].fields
