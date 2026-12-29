#!/usr/bin/env python3
"""
DEM_inventory.py

An inventory of the strip DEMs on disk, for runs over every DEM (such as
fit_DEM_bias): one row per strip, keyed by its 2-m name
(read_DEM_data.get_2m_filename, the key of DEM_block_stats.DEMBlockScreen),
with the file to use and the other copies.

Subcommands:

    list    find the DEM files in directories (given in order of preference)
            and choose one file per strip: the first 32-m copy, else the
            first 16-m copy, else the first copy at another resolution.
    meta    download the PGC metadata (json) of the chosen files that have
            none saved, into the meta directories where altimetryFit.get_pgc
            looks for them (only directories that exist).
    times   add each chosen file's acquisition time
            (read_DEM_data.DEM_acquisition_time, from the saved metadata
            only), its EPSG code and its bounds.

Example:
    DEM_inventory.py list -o inventory_AA.parquet --region AA \\
        /Volumes/ice1/ben/REMA/season_covers_v2/2*/32m /Volumes/ice1/ben/REMA/20*_*
    DEM_inventory.py meta inventory_AA.parquet --url_list_file /Volumes/ice1/ben/REMA/index/all_urls.txt
    DEM_inventory.py times inventory_AA.parquet
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd

from altimetryFit.get_pgc import pgc_base_name, meta_filename

# strip DEM files: SETSM_s2s041_WV01_20200213_{id1}_{id2}_32m_lsf_seg1_dem_filt.tif, or (newer)
# SETSM_s2s041_WV01_20200213_{id1}_{id2}_32m_seg1_dem_filt.tif
DEM_FILE_RE = re.compile(r'^SETSM_.*_(\d+)m_(?:.*_)?seg\d+_dem(?:_filt)?\.tif$')


def strip_key(filename):
    """the key of a strip: its 2-m file name (as read_DEM_data.get_2m_filename)"""
    from altimetryFit.read_DEM_data import get_2m_filename
    return get_2m_filename(filename)


def find_DEM_files(dirs):
    """
    The strip DEM files in each of dirs (not in subdirectories), as a
    DataFrame with columns file, dir_rank (the index of the directory in
    dirs), res (m), key; and a dict of the names skipped (other SETSM files)
    by directory.
    """
    rows, skipped = [], {}
    for rank, this_dir in enumerate(dirs):
        try:
            entries = list(os.scandir(this_dir))
        except FileNotFoundError:
            print(f'DEM_inventory: no directory {this_dir}', file=sys.stderr)
            continue
        for entry in entries:
            if not entry.name.startswith('SETSM_') or not entry.name.endswith('.tif'):
                continue
            m = DEM_FILE_RE.search(entry.name)
            if m is None or not entry.is_file():
                skipped.setdefault(this_dir, []).append(entry.name)
                continue
            rows.append({'file': os.path.join(this_dir, entry.name), 'dir_rank': rank,
                         'res': int(m.group(1)), 'key': strip_key(entry.name)})
    df = pd.DataFrame(rows, columns=['file', 'dir_rank', 'res', 'key'])
    return df, skipped


def choose_files(df):
    """
    One row per strip: the file to use (the first 32-m copy in the order of
    the directories, else the first 16-m copy, else the first copy at
    another resolution, finest first), its resolution and directory rank, the
    number of copies, and the other copies.
    """
    res_rank = np.where(df.res == 32, 0, np.where(df.res == 16, 1, 2))
    df = df.assign(res_rank=res_rank).sort_values(['key', 'res_rank', 'dir_rank', 'res', 'file'])
    first = df.groupby('key', sort=True).head(1).set_index('key')
    copies = df.groupby('key', sort=True)['file'].apply(list)
    out = first[['file', 'res', 'dir_rank']].copy()
    out['n_copies'] = copies.loc[out.index].apply(len).values
    out['other_files'] = [[f for f in fl if f != f0] for f0, fl in zip(out.file, copies.loc[out.index])]
    return out.reset_index()


def read_url_list(url_list_file):
    """a dict from the PGC name of each strip (the url's last element) to its url"""
    urls = {}
    with open(url_list_file, 'r') as fh:
        for line in fh:
            url = line.strip()
            if len(url) > 0:
                urls[url.rsplit('/', 1)[-1]] = url
    return urls


def download_meta(url, meta_file, timeout=60):
    """download the PGC metadata at url + '.json' into meta_file (written to a temporary file, then renamed)"""
    import requests
    r = requests.get(url + '.json', timeout=timeout)
    r.raise_for_status()
    meta = json.loads(r.content)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(meta_file), suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as fh:
            json.dump(meta, fh)
        os.chmod(tmp, 0o664)
        os.replace(tmp, meta_file)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return meta_file


def fetch_missing_meta(files, url_list_file, threads=4, dry_run=False):
    """
    Download the PGC metadata of files that have none saved.  Returns a dict
    of lists of files: 'present', 'fetched', 'no_url', 'no_meta_dir', 'failed'
    (with the error).
    """
    out = {'present': [], 'fetched': [], 'no_url': [], 'no_meta_dir': [], 'failed': []}
    todo = []
    for file in files:
        meta_file = meta_filename(file)
        if os.path.isfile(meta_file):
            out['present'].append(file)
        elif not os.path.isdir(os.path.dirname(meta_file)):
            out['no_meta_dir'].append(file)
        else:
            todo.append((file, meta_file))
    if len(todo) == 0:
        return out
    urls = read_url_list(url_list_file)
    jobs = []
    for file, meta_file in todo:
        url = urls.get(pgc_base_name(file))
        if url is None:
            out['no_url'].append(file)
        else:
            jobs.append((file, url, meta_file))
    if dry_run:
        out['would_fetch'] = [job[0] for job in jobs]
        return out
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(download_meta, url, meta_file): file for file, url, meta_file in jobs}
        for count, future in enumerate(concurrent.futures.as_completed(futures)):
            file = futures[future]
            try:
                future.result()
                out['fetched'].append(file)
            except Exception as e:
                out['failed'].append((file, str(e)))
            if (count+1) % 1000 == 0:
                print(f'DEM_inventory: {count+1} of {len(jobs)} downloads, {len(out["failed"])} failed', flush=True)
    return out


def file_time_and_bounds(file):
    """the acquisition time (from saved metadata only), its source, the EPSG code and the bounds of a DEM file"""
    from osgeo import gdal
    from altimetryFit.read_DEM_data import DEM_acquisition_time
    from altimetryFit.DEM_block_stats import DEM_EPSG
    out = {'file': file, 't_DEM': np.nan, 't_source': None, 'EPSG': None,
           'xmin': np.nan, 'xmax': np.nan, 'ymin': np.nan, 'ymax': np.nan, 'error': None}
    try:
        # no url list: no downloads, so the time is from saved metadata, another segment's metadata, or the filename
        out['t_DEM'], _, out['t_source'] = DEM_acquisition_time(file, pgc_url_file=None)
        ds = gdal.Open(file)
        gt = ds.GetGeoTransform()
        x = gt[0] + gt[1]*np.array([0, ds.RasterXSize])
        y = gt[3] + gt[5]*np.array([0, ds.RasterYSize])
        out.update(xmin=float(x.min()), xmax=float(x.max()), ymin=float(y.min()), ymax=float(y.max()))
        ds = None
        out['EPSG'] = DEM_EPSG(file)
    except Exception as e:
        out['error'] = str(e)
    return out


def times_and_bounds(files, processes=8):
    """file_time_and_bounds for each file, as a DataFrame (in the order of files)"""
    import multiprocessing
    with multiprocessing.Pool(processes) as pool:
        rows = pool.map(file_time_and_bounds, files, chunksize=64)
    return pd.DataFrame(rows)


def write_table(df, out_file):
    """write a DataFrame to parquet: a temporary file, then renamed"""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(out_file)), suffix='.tmp')
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out_file)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description='An inventory of the strip DEMs on disk: one file per strip '
                                     '(see the module docstring)')
    sub = parser.add_subparsers(dest='command', required=True)
    p_list = sub.add_parser('list', help='find the DEM files and choose one per strip')
    p_list.add_argument('dirs', nargs='+', help='directories (glob patterns allowed), in order of preference')
    p_list.add_argument('--out_file', '-o', required=True, help='output parquet file')
    p_list.add_argument('--region', required=True, help='region label written to each row (e.g. AA, GL)')
    p_meta = sub.add_parser('meta', help='download missing PGC metadata for the chosen files')
    p_meta.add_argument('inventory', help='inventory parquet file (from list)')
    p_meta.add_argument('--url_list_file', '-u', required=True, help='file listing the PGC url of each strip')
    p_meta.add_argument('--threads', type=int, default=4, help='concurrent downloads')
    p_meta.add_argument('--dry_run', action='store_true', help='count the downloads, do not download')
    p_times = sub.add_parser('times', help="add each chosen file's acquisition time, EPSG and bounds")
    p_times.add_argument('inventory', help='inventory parquet file (from list); rewritten with the new columns')
    p_times.add_argument('--processes', type=int, default=8)
    args = parser.parse_args(argv)

    if args.command == 'list':
        dirs = []
        for pattern in args.dirs:
            matches = sorted(d for d in glob.glob(pattern) if os.path.isdir(d))
            if len(matches) == 0:
                print(f'DEM_inventory: no directory matches {pattern}', file=sys.stderr)
            dirs += [d for d in matches if d not in dirs]
        files, skipped = find_DEM_files(dirs)
        inv = choose_files(files)
        inv.insert(1, 'region', args.region)
        inv['dir'] = [dirs[r] for r in inv.dir_rank]
        write_table(inv, args.out_file)
        print(f'DEM_inventory: {len(files)} files in {len(dirs)} directories, {len(inv)} strips')
        for this_dir, rank in zip(dirs, range(len(dirs))):
            print(f'  {this_dir}: {np.sum(files.dir_rank == rank)} files, {np.sum(inv.dir_rank == rank)} chosen')
        for this_dir, names in skipped.items():
            print(f'  skipped in {this_dir}: {len(names)} other SETSM tifs, e.g. {names[0]}')
        print('  chosen resolutions: ' + ', '.join(f'{res} m: {n}' for res, n in inv.res.value_counts().items()))
        return 0

    inv = pd.read_parquet(args.inventory)
    if args.command == 'meta':
        out = fetch_missing_meta(list(inv.file), args.url_list_file, threads=args.threads, dry_run=args.dry_run)
        for key, val in out.items():
            print(f'DEM_inventory meta: {key}: {len(val)}')
        for key in ['no_url', 'no_meta_dir', 'failed']:
            for item in out[key][:5]:
                print(f'  {key}: {item}')
        if not args.dry_run:
            log_file = os.path.splitext(args.inventory)[0] + '_meta_log.json'
            with open(log_file, 'w') as fh:
                json.dump({key: val for key, val in out.items() if key != 'present'}, fh, indent=1)
        return 0

    if args.command == 'times':
        tb = times_and_bounds(list(inv.file), processes=args.processes)
        inv = inv.drop(columns=[c for c in tb.columns if c != 'file' and c in inv.columns])
        inv = inv.merge(tb, on='file', how='left')
        write_table(inv, args.inventory)
        print(f'DEM_inventory times: {len(inv)} strips; time sources: '
              + ', '.join(f'{k}: {n}' for k, n in inv.t_source.value_counts(dropna=False).items())
              + f'; {inv.error.notna().sum()} errors')
        return 0


if __name__ == '__main__':
    sys.exit(main())
