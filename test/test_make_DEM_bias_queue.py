'''
make_DEM_bias_queue: the selection of DEMs that can have ICESat-2 data, their groups by tile and time bin (split
by count and area), and the run directory's lists, args copy, group table, and queue
'''
import os

import numpy as np
import pandas as pd

from scripts import make_DEM_bias_queue as mq


def _inventory():
    rows = []
    # tile (0, 0), 2020: 7 DEMs 10 km x 50 km; tile (1, 0), 2020: 1 DEM; tile (0, 0), 2021: 2 DEMs
    for k in range(7):
        rows.append({'file': f'/d/a{k}.tif', 't_DEM': 2020.2 + 0.05*k, 'xmin': 1.e4*k, 'xmax': 1.e4*k + 1.e4,
                     'ymin': 1.e4, 'ymax': 6.e4})
    rows.append({'file': '/d/b.tif', 't_DEM': 2020.5, 'xmin': 1.1e5, 'xmax': 1.2e5, 'ymin': 0., 'ymax': 5.e4})
    rows += [{'file': f'/d/c{k}.tif', 't_DEM': 2021.5, 'xmin': 0., 'xmax': 2.e4, 'ymin': 0., 'ymax': 2.e4}
             for k in range(2)]
    # too early for ICESat-2, and without a time
    rows.append({'file': '/d/old.tif', 't_DEM': 2016.0, 'xmin': 0., 'xmax': 1.e4, 'ymin': 0., 'ymax': 1.e4})
    rows.append({'file': '/d/notime.tif', 't_DEM': np.nan, 'xmin': 0., 'xmax': 1.e4, 'ymin': 0., 'ymax': 1.e4})
    return pd.DataFrame(rows).assign(error=None)


def test_select_and_group():
    sel, left_out = mq.select_DEMs(_inventory(), max_dt=1.5)
    assert len(sel) == 10 and left_out['before ICESat-2'] == 1 and left_out['no time or bounds'] == 1
    groups = mq.make_groups(sel, 'AA', max_DEMs=4)
    # 7 DEMs in tile (0, 0) in 2020 split in two parts of neighbours
    assert sorted(groups) == ['AA_E0_N0_2020_0', 'AA_E0_N0_2020_1', 'AA_E0_N0_2021', 'AA_E100_N0_2020']
    assert [len(groups[g]) for g in ['AA_E0_N0_2020_0', 'AA_E0_N0_2020_1']] == [4, 3]
    assert list(groups['AA_E0_N0_2020_0'].file) == [f'/d/a{k}.tif' for k in range(4)]
    # the area cap splits further: each 10 x 50 km DEM is 500 km^2
    groups = mq.make_groups(sel, 'AA', max_DEMs=40, max_area_km2=1100.)
    assert all(len(df) <= 2 for name, df in groups.items() if name.startswith('AA_E0_N0_2020'))
    assert sum(len(df) for df in groups.values()) == 10
    # bounds select by the DEMs' centres
    sel, left_out = mq.select_DEMs(_inventory(), bounds=[1.e5, 2.e5, -1.e5, 1.e5])
    assert list(sel.file) == ['/d/b.tif'] and left_out['outside bounds'] == 9


def test_queue_files(tmp_path):
    inv_file = str(tmp_path / 'inv.parquet')
    _inventory().to_parquet(inv_file)
    args_file = tmp_path / 'aa_args.txt'
    args_file.write_text('--ATL06T=/x/ATL06T/007\n--Hemisphere=-1\n')
    run_dir = str(tmp_path / 'run')
    assert mq.main(['--inventory', inv_file, '--region', 'AA', '--args_file', str(args_file), '--run_dir', run_dir,
                    '--ATL06T_version', 'v2026-12-16', '--max_DEMs', '4',
                    '--command_prefix', 'env OMP_NUM_THREADS=1']) == 0
    queue = open(os.path.join(run_dir, 'queue.txt')).read().splitlines()
    assert len(queue) == 4
    # largest groups first
    assert queue[0] == ('env OMP_NUM_THREADS=1 fit_DEM_bias.py @args/AA.txt --ATL06T_version=v2026-12-16 '
                        '--DEM_list=lists/AA_E0_N0_2020_0.txt --out_dir=.')
    assert open(os.path.join(run_dir, 'args', 'AA.txt')).read() == args_file.read_text()
    assert open(os.path.join(run_dir, 'lists', 'AA_E0_N0_2021.txt')).read() == '/d/c0.tif\n/d/c1.tif\n'
    groups = pd.read_parquet(os.path.join(run_dir, 'groups.parquet'))
    assert groups.N_DEMs.sum() == 10 and not groups.done.any()
    # the commands parse
    from altimetryFit.fit_DEM_bias import parse_inputs
    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        args = parse_inputs(queue[0].split()[3:])
    finally:
        os.chdir(cwd)
    assert args.group == 'AA_E0_N0_2020_0' and args.Hemisphere == -1 and len(args.DEM_files) == 4
    # a done group is left out of a new queue
    for table in ['models', 'blocks']:
        os.makedirs(os.path.join(run_dir, table), exist_ok=True)
        open(os.path.join(run_dir, table, 'AA_E0_N0_2021.parquet'), 'w').close()
    mq.main(['--inventory', inv_file, '--region', 'AA', '--args_file', str(args_file), '--run_dir', run_dir,
             '--ATL06T_version', 'v2026-12-16', '--max_DEMs', '4'])
    queue = open(os.path.join(run_dir, 'queue.txt')).read().splitlines()
    assert len(queue) == 3 and not any('AA_E0_N0_2021.txt' in line for line in queue)


def _cell_counts(t_spans, n=1000, xr=(-5.e4, 2.e5), yr=(-5.e4, 1.e5), epsg=3031):
    '''
    segment counts (ATL06T_cell_counts' format) of every level-10 S2 cell in a box: n segments in each cell for
    each (t0, t1) of t_spans (decimal years)
    '''
    import pyproj
    s2 = __import__('pytest').importorskip('altimetryData.s2')
    xg, yg = np.meshgrid(np.arange(xr[0], xr[1], 500.), np.arange(yr[0], yr[1], 500.))
    lon, lat = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True).transform(xg.ravel(), yg.ravel())
    cells = np.unique(s2.cell_ids(lon, lat, mq.COUNT_LEVEL))
    return pd.concat([pd.DataFrame({'cell_id': cells, 'row_count': n,
                                    'time_ns_min': np.int64((t0 - 1970.)*mq.NS_PER_YR),
                                    'time_ns_max': np.int64((t1 - 1970.)*mq.NS_PER_YR)}) for t0, t1 in t_spans],
                     ignore_index=True)


def test_segment_predictor():
    sel, _ = mq.select_DEMs(_inventory())
    # counts in 2020 (inside every DEM's window), 2016 (outside all), and 2021-2023 (half inside 2020.5 +- 1.5)
    P = mq.SegmentPredictor(_cell_counts([(2020., 2021.), (2016., 2016.5), (2021., 2023.)]), 3031, max_dt=1.5)
    b = sel[sel.file == '/d/b.tif']
    n_cells = len(P.DEM_cells(next(b.itertuples())))
    assert n_cells > 1
    assert np.isclose(P(b), 1000*n_cells*(1 + 0.5))
    # a group's cells are the union of its DEMs' cells; its window spans its DEMs' times
    a = sel[sel.file.str.startswith('/d/a')]
    assert P(a.iloc[:2]) < P(a.iloc[:1]) + P(a.iloc[1:2])
    assert max(P(a.iloc[[k]]) for k in range(7)) < P(a) < sum(P(a.iloc[[k]]) for k in range(7))
    # the cap splits a group, and a single DEM can exceed it
    cap = 1.2*max(P(a.iloc[[k]]) for k in range(7))
    groups = mq.make_groups(sel, 'AA', max_DEMs=40, max_segments=cap, predictor=P)
    parts = [df for name, df in groups.items() if name.startswith('AA_E0_N0_2020')]
    assert len(parts) > 1 and sum(len(df) for df in parts) == 7
    assert all(len(df) == 1 or P(df) <= cap for df in parts)
    groups = mq.make_groups(sel, 'AA', max_DEMs=40, max_segments=1., predictor=P)
    assert all(len(df) == 1 for df in groups.values()) and len(groups) == 10


def test_queue_segment_cap(tmp_path):
    inv_file = str(tmp_path / 'inv.parquet')
    _inventory().to_parquet(inv_file)
    counts_file = str(tmp_path / 'counts.parquet')
    _cell_counts([(2020., 2021.)]).to_parquet(counts_file)
    args_file = tmp_path / 'aa_args.txt'
    args_file.write_text('--ATL06T=/x/ATL06T/007\n--Hemisphere=-1\n')
    run_dir = str(tmp_path / 'run')
    base = ['--inventory', inv_file, '--region', 'AA', '--args_file', str(args_file), '--run_dir', run_dir,
            '--ATL06T_version', 'v2026-12-16']
    with __import__('pytest').raises(SystemExit):
        mq.main(base + ['--max_segments', '1'])
    assert mq.main(base + ['--cell_counts', counts_file, '--max_segments', '0.4']) == 0
    groups = pd.read_parquet(os.path.join(run_dir, 'groups.parquet'))
    assert groups.N_DEMs.sum() == 10
    assert ((groups.N_DEMs == 1) | (groups.predicted_segments <= 0.4e6)).all()
    # the queue holds the groups by predicted segments, largest first
    queue = open(os.path.join(run_dir, 'queue.txt')).read().splitlines()
    order = groups.sort_values(['predicted_segments', 'group'], ascending=[False, True]).group
    assert [line.split('--DEM_list=lists/')[1].split('.txt')[0] for line in queue] == list(order)


def test_no_CRS():
    # a file without georeferencing has pixel-coordinate bounds and no EPSG
    inv = _inventory().assign(EPSG=3031.)
    inv.loc[inv.file == '/d/b.tif', 'EPSG'] = np.nan
    sel, left_out = mq.select_DEMs(inv)
    assert left_out['no CRS'] == 1 and '/d/b.tif' not in set(sel.file) and len(sel) == 9
