#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_DEM_bias_queue.py: groups of DEM strips and the queue of fit_DEM_bias.py commands that fit them.

The strips of a DEM inventory (altimetryFit.DEM_inventory: one file per strip, with its time and bounds) are
grouped by the tile (--tile_size) holding the centre of their bounds and by the bin (--time_bin, years) holding
their time.  A group larger than --max_DEMs DEMs, or whose union of DEM bounds covers more than --max_area_km2,
or whose ICESat-2 read is predicted to hold more than --max_segments segments, is split into parts of strips close
together (sorted north to south, then west to east).  Each group is fit by one fit_DEM_bias.py command, from one
ICESat-2 read.

The prediction (SegmentPredictor), from the segment counts of the ATL06T version's level-10 S2 cells (--cell_counts,
made by ATL06T_cell_counts if the file does not exist), counts the segments under the DEMs' boxes within --max_dt
of the group's DEM times.  It is an upper bound: the reads, of the DEMs' footprints, held 0.3 to 0.8 times the
prediction in tests.  The memory of a job follows the number of segments read.

In --run_dir, the script writes:
    args/<region>.txt : a copy of --args_file (the fit's arguments), read by each command
    lists/<group>.txt : the DEM files of each group
    groups.parquet : the groups: name, number of DEMs, tile, time bin, time range, union area of the DEMs' bounds,
        predicted segments (with --cell_counts)
    queue.txt : one command per group, largest groups first (by predicted segments with --cell_counts, else by
        number of DEMs), to run in run_dir (e.g. with pboss.py -s queue.txt)
Each command reads the ATL06T version resolved when the queue is made (--ATL06T_version, or the current
version of --ATL06T), so the whole run reads one version.  Groups whose tables exist in run_dir are left out
unless --all.  DEMs too early or too late to have ICESat-2 data within --max_dt of their time, and those
without a time, bounds or CRS, are left out.
"""
import os
import sys
import shutil
import argparse
import numpy as np
import pandas as pd

# the first ICESat-2 ATL06 data, decimal year (2018-10-14)
IS2_START = 2018.79
# the S2 level of the cell counts that predict the segments of a read (cells about 10 km across)
COUNT_LEVEL = 10
NS_PER_YR = 365.25*86400.e9


def ATL06T_cell_counts(version_dir, level=COUNT_LEVEL, threads=8):
    """
    The segment counts of an ATL06T version's S2 cells at a level of its statistics (STAT_LEVELS), from the
    statistics row groups of its data files: a DataFrame with one row per cell and file (cell_id, row_count,
    time_ns_min, time_ns_max: Unix-epoch ns).
    """
    import glob
    import json
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor

    def one(path):
        pf = pq.ParquetFile(path)
        meta = json.loads(pf.metadata.metadata[b'altimetry_data'])
        return pf.read_row_group(meta['row_group_of_level'][str(level)],
                                 columns=['cell_id', 'row_count', 'time_ns_min', 'time_ns_max']).to_pandas()
    files = sorted(glob.glob(os.path.join(version_dir, 'ATL06S_*.parquet')))
    if len(files) == 0:
        raise FileNotFoundError(f'make_DEM_bias_queue: no ATL06S data files in {version_dir}')
    with ThreadPoolExecutor(threads) as ex:
        return pd.concat(list(ex.map(one, files)), ignore_index=True)


class SegmentPredictor:
    """
    The number of ICESat-2 segments that the read of a group of DEMs can hold, from the segment counts of S2 cells
    (ATL06T_cell_counts): those of the cells under the DEMs' bounds (sampled every `step` m), in the cells' times
    within max_dt of the group's DEM times (as a fraction of each count's time span).  An upper bound: the read
    covers the DEMs' footprints, not their boxes.  The cells of each DEM (an index label of the inventory) are
    kept for later groups.
    """
    def __init__(self, counts, epsg, max_dt=1.5, step=3000., level=COUNT_LEVEL):
        import pyproj
        cell = np.asarray(counts.cell_id, dtype=np.uint64)
        order = np.argsort(cell, kind='stable')
        self.cell = cell[order]
        self.n = np.asarray(counts.row_count, dtype=float)[order]
        self.t0 = np.asarray(counts.time_ns_min, dtype=float)[order]
        self.t1 = np.asarray(counts.time_ns_max, dtype=float)[order]
        self.max_dt, self.step, self.level = max_dt, step, level
        self.xform = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
        self._cells = {}

    def DEM_cells(self, row):
        from altimetryData import s2
        x = np.arange(row.xmin, row.xmax + self.step, self.step).clip(row.xmin, row.xmax)
        y = np.arange(row.ymin, row.ymax + self.step, self.step).clip(row.ymin, row.ymax)
        xg, yg = np.meshgrid(x, y)
        lon, lat = self.xform.transform(xg.ravel(), yg.ravel())
        return np.unique(s2.cell_ids(lon, lat, self.level))

    def __call__(self, df):
        """the predicted number of segments for the DEMs of df (rows of an inventory)"""
        for label, row in zip(df.index, df.itertuples()):
            if label not in self._cells:
                self._cells[label] = self.DEM_cells(row)
        cells = np.unique(np.concatenate([self._cells[label] for label in df.index]))
        lo = np.searchsorted(self.cell, cells, 'left')
        hi = np.searchsorted(self.cell, cells, 'right')
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)] + [np.zeros(0, dtype=int)])
        w0 = (df.t_DEM.min() - self.max_dt - 1970.)*NS_PER_YR
        w1 = (df.t_DEM.max() + self.max_dt - 1970.)*NS_PER_YR
        t0, t1 = self.t0[idx], self.t1[idx]
        span = t1 - t0
        overlap = np.clip(np.minimum(t1, w1) - np.maximum(t0, w0), 0, None)
        frac = np.where(span > 0, overlap/np.where(span > 0, span, 1.), ((t0 >= w0) & (t0 <= w1)).astype(float))
        return float(np.sum(self.n[idx]*frac))


def union_area_km2(df):
    """area (km^2) of the union of the DEMs' bounding boxes"""
    import shapely
    boxes = shapely.box(df.xmin.values, df.ymin.values, df.xmax.values, df.ymax.values)
    return shapely.union_all(boxes).area/1.e6


def split_group(df, max_DEMs, max_area_km2=None, max_segments=None, predictor=None):
    """
    Split the DEMs of a group (a DataFrame) into parts of no more than max_DEMs, of union area no larger
    than max_area_km2, and of no more than max_segments predicted ICESat-2 segments (predictor: a
    SegmentPredictor), of DEMs close together.  A single DEM can be larger.  Returns a list of DataFrames.
    """
    df = df.assign(_yc=-(df.ymin + df.ymax)/2, _xc=(df.xmin + df.xmax)/2).sort_values(['_yc', '_xc'])
    df = df.drop(columns=['_yc', '_xc'])
    n_parts = int(np.ceil(len(df)/max_DEMs))
    while True:
        parts = [part for part in np.array_split(np.arange(len(df)), n_parts) if part.size > 0]
        parts = [df.iloc[part] for part in parts]
        if n_parts >= len(df) or all(len(part) == 1 or (
                (max_area_km2 is None or union_area_km2(part) <= max_area_km2)
                and (max_segments is None or predictor(part) <= max_segments)) for part in parts):
            return parts
        n_parts += 1


def make_groups(inv, region, tile_size=1.e5, time_bin=1., max_DEMs=40, max_area_km2=None, max_segments=None,
                predictor=None):
    """
    The groups of an inventory's DEMs: a dict {group name: DataFrame of its DEMs}.  Names are
    <region>_E<x km>_N<y km>_<time bin start>[_<part>], with the tile's lower-left corner in km.  max_segments
    (with predictor, a SegmentPredictor) caps the predicted ICESat-2 segments of a group.
    """
    if max_segments is not None and predictor is None:
        raise ValueError('make_groups: max_segments needs a predictor')
    xc = (inv.xmin + inv.xmax)/2
    yc = (inv.ymin + inv.ymax)/2
    inv = inv.assign(_ix=np.floor(xc/tile_size).astype(int), _iy=np.floor(yc/tile_size).astype(int),
                     _it=np.floor(inv.t_DEM/time_bin).astype(int))
    groups = {}
    for (ix, iy, it), df in inv.groupby(['_ix', '_iy', '_it']):
        t0 = it*time_bin
        t_name = f'{t0:.0f}' if float(t0).is_integer() else f'{t0:.2f}'
        base = f'{region}_E{ix*tile_size/1000:.0f}_N{iy*tile_size/1000:.0f}_{t_name}'
        parts = split_group(df.drop(columns=['_ix', '_iy', '_it']), max_DEMs, max_area_km2,
                            max_segments=max_segments, predictor=predictor)
        for k, part in enumerate(parts):
            groups[base if len(parts) == 1 else f'{base}_{k}'] = part
    return groups


def select_DEMs(inv, max_dt=1.5, t_IS2=(IS2_START, None), bounds=None):
    """
    The inventory's DEMs that can have ICESat-2 data within max_dt (t_IS2: the first and last ICESat-2 times;
    None: no limit), with a time, bounds and (if the inventory has an EPSG column) a CRS, and (bounds: [xmin, xmax, ymin, ymax]) whose bounds' centres are
    in bounds.  Returns (selected, counts of those left out by reason).
    """
    left_out = {}
    ok = inv.t_DEM.notna() & inv.xmin.notna() & inv.ymin.notna() & inv.xmax.notna() & inv.ymax.notna()
    if 'error' in inv.columns:
        ok &= inv.error.isna()
    left_out['no time or bounds'] = int((~ok).sum())
    if 'EPSG' in inv.columns:
        # files without georeferencing: their bounds are pixel coordinates
        no_crs = ok & inv.EPSG.isna()
        left_out['no CRS'] = int(no_crs.sum())
        ok &= ~no_crs
    early = ok & (inv.t_DEM < t_IS2[0] - max_dt)
    left_out['before ICESat-2'] = int(early.sum())
    late = ok & (inv.t_DEM > t_IS2[1] + max_dt) if t_IS2[1] is not None else ok & False
    left_out['after ICESat-2'] = int(late.sum())
    keep = ok & ~early & ~late
    if bounds is not None:
        xc, yc = (inv.xmin + inv.xmax)/2, (inv.ymin + inv.ymax)/2
        inside = (xc >= bounds[0]) & (xc < bounds[1]) & (yc >= bounds[2]) & (yc < bounds[3])
        left_out['outside bounds'] = int((keep & ~inside).sum())
        keep &= inside
    return inv[keep], left_out


def resolve_ATL06T_version(ATL06T, hemisphere):
    from altimetryFit.fit_DEM_bias import ICESat2_sources
    return ICESat2_sources(ATL06T=ATL06T, hemisphere=hemisphere)[1]['version']


def ATL06T_version_dir(ATL06T, version, hemisphere):
    """the directory of an ATL06T version (the database of the hemisphere, for a release directory)"""
    from altimetryFit.fit_DEM_bias import ICESat2_sources
    archive = ICESat2_sources(ATL06T=ATL06T, ATL06T_version=version, hemisphere=hemisphere)[1]
    return os.path.join(archive['root'], archive['version'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inventory', required=True, help='inventory parquet file (DEM_inventory list + times)')
    parser.add_argument('--region', required=True, help='region name (e.g. AA, GL), the start of group names')
    parser.add_argument('--args_file', required=True,
                        help='fit_DEM_bias.py arguments (one per line: --ATL06T, --Hemisphere, masks, tides, ...)')
    parser.add_argument('--run_dir', required=True, help='directory of the run (lists, queue, tables)')
    parser.add_argument('--ATL06T', help='ATL06T database or release directory, to resolve the version '
                                         '(default: the --ATL06T of args_file)')
    parser.add_argument('--ATL06T_version', help='ATL06T version for every command (default: the current one)')
    parser.add_argument('--Hemisphere', '-H', type=int, help='1 or -1 (default: the --Hemisphere of args_file)')
    parser.add_argument('--tile_size', type=float, default=1.e5, help='size (m) of the tiles that group DEMs')
    parser.add_argument('--time_bin', type=float, default=1., help='size (yr) of the time bins that group DEMs')
    parser.add_argument('--max_DEMs', type=int, default=40, help='most DEMs in a group')
    parser.add_argument('--max_area_km2', type=float, help="largest union area of a group's DEM bounds")
    parser.add_argument('--cell_counts', help="parquet file of the ATL06T version's segment counts in S2 cells, "
                                              'to predict the segments of each read (made if it does not exist)')
    parser.add_argument('--max_segments', type=float,
                        help='most predicted ICESat-2 segments (millions) in a group (needs --cell_counts)')
    parser.add_argument('--max_dt', type=float, default=1.5,
                        help='leave out DEMs further than this (yr) from the ICESat-2 data')
    parser.add_argument('--t_IS2_end', type=float, help='time of the last ICESat-2 data (default: no limit)')
    parser.add_argument('--bounds', type=float, nargs=4, metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'),
                        help="only DEMs whose bounds' centres are in these bounds")
    parser.add_argument('--command_prefix', default='',
                        help='text before each command (e.g. "env PYTHONPATH=... OMP_NUM_THREADS=1")')
    parser.add_argument('--extra_args', default='', help='more fit_DEM_bias.py arguments for every command')
    parser.add_argument('--all', action='store_true', help='also list the groups whose tables exist')
    args = parser.parse_args(argv)

    from altimetryFit import DEM_bias_tables
    with open(args.args_file) as fh:
        fit_args = [line.strip() for line in fh if line.strip() and not line.strip().startswith('#')]

    def arg_value(name):
        for item in fit_args:
            if item.startswith(name + '='):
                return item.split('=', 1)[1]
        return None
    ATL06T = args.ATL06T or arg_value('--ATL06T')
    hemisphere = args.Hemisphere if args.Hemisphere is not None else arg_value('--Hemisphere')
    if hemisphere is None:
        parser.error('give --Hemisphere, or --Hemisphere=... in args_file')
    hemisphere = int(hemisphere)
    if args.max_segments is not None and args.cell_counts is None:
        parser.error('--max_segments needs --cell_counts')
    version = args.ATL06T_version
    if version is None:
        if ATL06T is None:
            parser.error('give --ATL06T or --ATL06T_version, or --ATL06T=... in args_file')
        version = resolve_ATL06T_version(ATL06T, hemisphere)
    predictor = None
    if args.cell_counts is not None:
        if not os.path.isfile(args.cell_counts):
            if ATL06T is None:
                parser.error('give --ATL06T, or --ATL06T=... in args_file, to make --cell_counts')
            version_dir = ATL06T_version_dir(ATL06T, version, hemisphere)
            print(f'make_DEM_bias_queue: counting the segments of {version_dir} in {args.cell_counts}')
            ATL06T_cell_counts(version_dir).to_parquet(args.cell_counts)
        predictor = SegmentPredictor(pd.read_parquet(args.cell_counts), 3031 if hemisphere == -1 else 3413,
                                     max_dt=args.max_dt)

    inv = pd.read_parquet(args.inventory)
    selected, left_out = select_DEMs(inv, max_dt=args.max_dt, t_IS2=(IS2_START, args.t_IS2_end),
                                     bounds=args.bounds)
    groups = make_groups(selected, args.region, tile_size=args.tile_size, time_bin=args.time_bin,
                         max_DEMs=args.max_DEMs, max_area_km2=args.max_area_km2,
                         max_segments=None if args.max_segments is None else args.max_segments*1.e6,
                         predictor=predictor)
    size = {name: (predictor(df) if predictor is not None else len(df)) for name, df in groups.items()}

    run_dir = args.run_dir
    for sub in ['args', 'lists']:
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    args_copy = os.path.join('args', args.region + '.txt')
    if os.path.abspath(args.args_file) != os.path.abspath(os.path.join(run_dir, args_copy)):
        shutil.copyfile(args.args_file, os.path.join(run_dir, args_copy))
    rows, commands, n_done = [], [], 0
    for name, df in sorted(groups.items(), key=lambda item: (-size[item[0]], item[0])):
        list_file = os.path.join('lists', name + '.txt')
        with open(os.path.join(run_dir, list_file), 'w') as fh:
            fh.write('\n'.join(df.file) + '\n')
        done = DEM_bias_tables.job_done(run_dir, name)
        n_done += int(done)
        rows.append({'group': name, 'N_DEMs': len(df), 't_min': df.t_DEM.min(), 't_max': df.t_DEM.max(),
                     'xmin': df.xmin.min(), 'ymin': df.ymin.min(), 'xmax': df.xmax.max(), 'ymax': df.ymax.max(),
                     'union_area_km2': union_area_km2(df), 'done': done}
                    | ({'predicted_segments': size[name]} if predictor is not None else {}))
        if done and not args.all:
            continue
        commands.append(' '.join(jj for jj in [args.command_prefix, 'fit_DEM_bias.py', '@' + args_copy,
                                                f'--ATL06T_version={version}', args.extra_args,
                                                f'--DEM_list={list_file}', '--out_dir=.'] if jj))
    pd.DataFrame(rows).to_parquet(os.path.join(run_dir, 'groups.parquet'))
    with open(os.path.join(run_dir, 'queue.txt'), 'w') as fh:
        fh.write('\n'.join(commands) + ('\n' if commands else ''))
    sizes = np.array([len(df) for df in groups.values()])
    if predictor is not None and len(groups):
        seg = np.array(list(size.values()))/1.e6
        print(f'make_DEM_bias_queue: predicted segments per group (millions): median {np.median(seg):.1f}, '
              f'max {seg.max():.1f}')
    print(f'make_DEM_bias_queue: {len(selected)} of {len(inv)} DEMs in {len(groups)} groups '
          f'(DEMs per group: median {np.median(sizes) if sizes.size else 0:.0f}, max {sizes.max() if sizes.size else 0}); '
          f'{len(commands)} commands in {os.path.join(run_dir, "queue.txt")} ({n_done} groups done); '
          f'ATL06T version {version}')
    print('  left out: ' + ', '.join(f'{key}: {val}' for key, val in left_out.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
