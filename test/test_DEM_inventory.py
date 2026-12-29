'''
DEM_inventory: finding strip DEMs, choosing one file per strip, and fetching missing PGC metadata; and the
get_pgc helpers it uses
'''
import json
import os

import pandas as pd
import pytest

from altimetryFit import DEM_inventory as inv
from altimetryFit.get_pgc import pgc_base_name, meta_filename, get_pgc_url

STRIP = 'SETSM_s2s041_WV01_20200213_10200100929E7C00_1020010090453100'


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w'):
        pass
    return str(path)


def test_pgc_names(tmp_path):
    f = f'/a/b/season/32m/{STRIP}_32m_lsf_seg1_dem_filt.tif'
    assert pgc_base_name(f) == f'{STRIP}_2m_lsf_seg1'
    assert pgc_base_name(f'{STRIP}_16m_seg2_dem.tif') == f'{STRIP}_2m_seg2'
    assert meta_filename(f) == f'/a/b/season/meta/{STRIP}_2m_lsf_seg1.json'
    # the url of seg1 is not the url of seg10
    url_file = tmp_path / 'urls.txt'
    url_file.write_text(f'https://x/strips/{STRIP}_2m_lsf_seg10\nhttps://x/strips/{STRIP}_2m_lsf_seg1\n')
    assert get_pgc_url(f, str(url_file)) == f'https://x/strips/{STRIP}_2m_lsf_seg1'
    with pytest.raises(IndexError):
        get_pgc_url(f.replace('seg1', 'seg2'), str(url_file))


def test_find_and_choose(tmp_path):
    old, new, res16 = tmp_path / 'old', tmp_path / 'new/32m', tmp_path / 'new/16m'
    files = {
        'old32': _touch(old / f'{STRIP}_32m_lsf_seg1_dem_filt.tif'),
        'new32': _touch(new / f'{STRIP}_32m_lsf_seg1_dem_filt.tif'),
        'new16': _touch(res16 / f'{STRIP}_16m_lsf_seg1_dem_filt.tif'),
        'only16': _touch(res16 / f'{STRIP}_16m_lsf_seg2_dem_filt.tif'),
        'newname': _touch(new / f'{STRIP}_32m_seg3_dem_filt.tif'),
    }
    _touch(new / f'{STRIP}_32m_lsf_seg1_dem_filt_plane_mask.tif')
    _touch(new / 'GeoIndex.h5')
    # the 16-m directory first: a 32-m copy still wins; between 32-m copies, the first directory
    df, skipped = inv.find_DEM_files([str(res16), str(new), str(old)])
    assert len(df) == 5
    assert list(skipped.values()) == [[f'{STRIP}_32m_lsf_seg1_dem_filt_plane_mask.tif']]
    chosen = inv.choose_files(df).set_index('key')
    seg1 = chosen.loc[f'{STRIP}_2m_lsf_seg1_dem.tif']
    assert seg1.file == files['new32'] and seg1.res == 32 and seg1.n_copies == 3
    assert sorted(seg1.other_files) == sorted([files['old32'], files['new16']])
    assert chosen.loc[f'{STRIP}_2m_lsf_seg2_dem.tif'].file == files['only16']
    assert chosen.loc[f'{STRIP}_2m_seg3_dem.tif'].file == files['newname']
    assert len(chosen) == 3


def test_list_command(tmp_path):
    f = _touch(tmp_path / 'a/32m' / f'{STRIP}_32m_lsf_seg1_dem_filt.tif')
    out = tmp_path / 'inv.parquet'
    assert inv.main(['list', '-o', str(out), '--region', 'AA', str(tmp_path / '*/32m')]) == 0
    df = pd.read_parquet(out)
    assert list(df.file) == [f] and list(df.region) == ['AA'] and list(df.dir) == [str(tmp_path / 'a/32m')]


def test_fetch_missing_meta(tmp_path, monkeypatch):
    with_meta = _touch(tmp_path / 's1/32m' / f'{STRIP}_32m_lsf_seg1_dem_filt.tif')
    _touch(meta_filename(with_meta))
    to_fetch = _touch(tmp_path / 's1/32m' / f'{STRIP}_32m_lsf_seg2_dem_filt.tif')
    no_url = _touch(tmp_path / 's1/32m' / f'{STRIP}_32m_lsf_seg3_dem_filt.tif')
    no_dir = _touch(tmp_path / 's2/32m' / f'{STRIP}_32m_lsf_seg4_dem_filt.tif')
    url_file = tmp_path / 'urls.txt'
    url_file.write_text('\n'.join(f'https://x/{STRIP}_2m_lsf_seg{k}' for k in (1, 2, 4)) + '\n')

    class Response:
        content = json.dumps({'properties': {'datetime': '2020-02-13T12:00:00Z'}}).encode()

        def raise_for_status(self):
            pass
    asked = []

    def fake_get(url, timeout=None):
        asked.append(url)
        return Response()
    import requests
    monkeypatch.setattr(requests, 'get', fake_get)
    out = inv.fetch_missing_meta([with_meta, to_fetch, no_url, no_dir], str(url_file))
    assert out['present'] == [with_meta] and out['fetched'] == [to_fetch]
    assert out['no_url'] == [no_url] and out['no_meta_dir'] == [no_dir] and out['failed'] == []
    assert asked == [f'https://x/{STRIP}_2m_lsf_seg2.json']
    with open(meta_filename(to_fetch)) as fh:
        assert json.load(fh)['properties']['datetime'] == '2020-02-13T12:00:00Z'
    # no temporary files left
    assert sorted(os.listdir(tmp_path / 's1/meta')) == [f'{STRIP}_2m_lsf_seg1.json', f'{STRIP}_2m_lsf_seg2.json']
