#!/usr/bin/env python
"""
Misfit between ICESat-2 and a DEM in fixed blocks, and a screen that removes
DEM data in blocks where the misfit is large

For each DEM, the blocks (block_size squares on a fixed grid, edges on
multiples of block_size, so that every DEM and every fit tile shares them) that
hold valid DEM data inside a mask (grounded ice) are found, and ICESat-2 ATL06
data within dt_max of the DEM's acquisition time are read for them (with
read_ICESat2's edits, without decimation).  The DEM is interpolated at the
ICESat-2 points inside the mask, and in each block the misfit
r = z_IS2 - z_DEM is fit with

    r = delta_h + dh_dt * (t - t_DEM)

with three-sigma editing (sigma = RDE of the kept residuals; the first edit
uses the median and the median absolute deviation, which are robust to a
blunder covering up to half of the block).  When the ICESat-2 data in a block span less than min_t_span (all from
about one time), dh_dt is not fit (it is degenerate with delta_h) and is NaN.

Each block's statistics:
    xmin, ymin, xmax, ymax : block bounds
    DEM_area_km2 : valid DEM area inside the mask
    N_points : ICESat-2 points inside the mask on valid DEM data
    N_points_edited : of these, the number removed by the three-sigma edit
    delta_h, dh_dt : the fit (m, m/yr); delta_h is the misfit at t_DEM
    RDE_0 : robust spread (half the 16-84 percentile range) of the residuals
          of all N_points about the fit: a block with more than about 16% of
          its points in error (a blunder) has a large RDE_0 even though the
          edit removes those points from the fit.  (Called RDE before
          2026-12-17; collect() renames it.  RDE is now the RDE after a fit of
          the DEM's bias, in fit_DEM_bias's blocks tables.)
    sigma_kept : standard deviation of the kept residuals
    t_span, N_days : time span (yr) and number of distinct days of the data
Blocks with DEM data in the mask but no ICESat-2 data are listed with
N_points=0.

One GeoJSON file is written per DEM (<DEM name>_IS2_blocks.geojson, block
polygons in the DEM's projection), and collect() gathers the GeoJSON files of
a directory into one GeoParquet table (DEM_block_stats.parquet).

DEMBlockScreen reads these tables, or the blocks tables of fit_DEM_bias
(altimetryFit.DEM_bias_tables; their RDE is the RDE after the fit of each
DEM's bias), and removes the DEM data in the blocks that
fail its tests (see DEMBlockScreen.bad_blocks); read_DEM_data applies it.  DEMs
are matched by their 2-m name (read_DEM_data.get_2m_filename), so statistics
from the 32-m DEMs also apply to other resolutions of the same DEM.

usage:
    DEM_block_stats.py DEM_files ... --IS2_GI_files GLOB --mask_file FILE [options]
    DEM_block_stats.py --collect DIR [--out_file FILE]
"""
import os
import re
import glob
import json
import argparse
import numpy as np
import pandas as pd
import pointCollection as pc
from osgeo import gdal, osr

from altimetryFit.read_ICESat2 import read_ICESat2
from altimetryFit.read_DEM_data import DEM_acquisition_time, get_2m_filename

gdal.UseExceptions()

STAT_FIELDS = ['DEM_area_km2', 'N_points', 'N_points_edited', 'delta_h', 'dh_dt', 'RDE_0',
               'sigma_kept', 't_span', 'N_days']
SUFFIX = '_IS2_blocks.geojson'


def RDE(x):
    """Robust spread: half the difference between the 84th and 16th percentiles"""
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    p = np.percentile(x, [16, 84])
    return (p[1] - p[0]) / 2


def block_fit(r, t, t_DEM, min_t_span=0.25, sigma_min=0.05, max_iterations=20):
    """
    Three-sigma-edited fit of r = delta_h + dh_dt*(t - t_DEM) to the misfits of one block

    Returns a dict with delta_h, dh_dt, N_points, N_points_edited, RDE_0, sigma_kept, t_span, N_days
    """
    good = np.isfinite(r) & np.isfinite(t)
    r, t = r[good], t[good]
    out = {'N_points': int(r.size), 'N_points_edited': 0, 'delta_h': np.nan, 'dh_dt': np.nan,
           'RDE_0': np.nan, 'sigma_kept': np.nan, 't_span': np.nan, 'N_days': 0}
    if r.size == 0:
        return out
    out['t_span'] = float(np.ptp(t))
    out['N_days'] = int(np.unique(np.round(t*365.25)).size)
    if r.size < 10:
        return out

    def rate_resolved(ii):
        # the rate is fit only to data spanning min_t_span years on 2 or more days
        return np.ptp(t[ii]) >= min_t_span and np.unique(np.round(t[ii]*365.25)).size >= 2

    G = np.c_[np.ones_like(t), t - t_DEM]
    # start from the median and the median absolute deviation (robust to
    # blunders covering up to half of the block; the RDE is robust to only 16%)
    m = np.array([np.median(r), 0.])
    res = r - G @ m
    keep = np.abs(res) < 3*max(sigma_min, 1.4826*np.median(np.abs(res)))
    fit_rate = False
    for _ in range(max_iterations):
        if keep.sum() < 4:
            break
        # editing can remove all the data of one date: then fit only the offset
        fit_rate = rate_resolved(keep)
        cols = [0, 1] if fit_rate else [0]
        m = np.zeros(2)
        m[cols] = np.linalg.lstsq(G[keep][:, cols], r[keep], rcond=None)[0]
        res = r - G @ m
        sigma = max(sigma_min, RDE(res[keep]))
        new_keep = np.abs(res) < 3*sigma
        if np.all(new_keep == keep):
            break
        keep = new_keep
    out['delta_h'] = float(m[0])
    if fit_rate:
        out['dh_dt'] = float(m[1])
    out['N_points_edited'] = int(r.size - keep.sum())
    out['RDE_0'] = float(RDE(res))
    if keep.sum() > 1:
        out['sigma_kept'] = float(np.std(res[keep]))
    return out


# projection names for DEMs whose WKT gdal cannot identify (e.g. some ArcticDEM
# strips have a LOCAL_CS with no authority code)
KNOWN_PROJECTION_NAMES = {'Polar Stereographic North': '3413',
                          'Antarctic Polar Stereographic': '3031'}


def DEM_EPSG(DEM_file):
    """
    EPSG code (a string) of a DEM's projection, or None if it cannot be identified
    """
    wkt = gdal.Open(DEM_file).GetProjection()
    try:
        srs = osr.SpatialReference(wkt=wkt)
        if srs.GetAuthorityCode(None) is None:
            srs.AutoIdentifyEPSG()
        code = srs.GetAuthorityCode(None)
        if code is not None:
            return code
    except Exception:
        pass
    for name, code in KNOWN_PROJECTION_NAMES.items():
        if name in wkt:
            return code
    return None


class mask_reader:
    """
    Nearest-neighbour lookup of a mask raster (True where the raster equals keep_val)

    band can be an integer (counted from 1) or 'nearest:T0:T1', for a mask with
    one band per time, evenly spaced from T0 to T1: the band nearest the time
    given to read() is used.
    """
    def __init__(self, mask_file, keep_val=1, band=1):
        self.mask_file = mask_file
        self.keep_val = keep_val
        self.band = band

    def band_for_time(self, t):
        if isinstance(self.band, str) and self.band.startswith('nearest'):
            t0, t1 = [float(jj) for jj in self.band.split(':')[1:3]]
            n_bands = gdal.Open(self.mask_file).RasterCount
            return int(np.argmin(np.abs(np.linspace(t0, t1, n_bands) - t))) + 1
        return int(self.band)

    def read(self, bounds, t=None):
        band = self.band_for_time(t)
        # keep the raster's values where they equal its nodata value (the
        # BedMachine ocean mask's nodata value is 0, the grounded-ice value)
        ds = gdal.Open(self.mask_file)
        nodata = ds.GetRasterBand(band).GetNoDataValue()
        ds = None
        fill_value = nodata if nodata is not None and np.isfinite(nodata) else np.nan
        M = pc.grid.data().from_geotif(self.mask_file, bounds=bounds, bands=[band], fill_value=fill_value)
        z = M.z[:, :, 0] if M.z.ndim == 3 else M.z
        M.z = z == self.keep_val
        return M


def in_mask(M, x, y):
    """True for points in cells of M (a grid of booleans) that are True; nearest neighbour"""
    out = np.zeros(np.shape(x), dtype=bool)
    if M is None or M.z.size == 0:
        return out
    dx, dy = M.x[1] - M.x[0], M.y[1] - M.y[0]
    col = np.round((x - M.x[0])/dx).astype(int)
    row = np.round((y - M.y[0])/dy).astype(int)
    ok = (col >= 0) & (col < M.z.shape[1]) & (row >= 0) & (row < M.z.shape[0])
    out[ok] = M.z[row[ok], col[ok]]
    return out


def block_ids(x, y, block_size):
    return np.floor(x/block_size).astype(int), np.floor(y/block_size).astype(int)


def read_IS2_for_blocks(blocks, block_size, gI_files, t_range):
    """
    ICESat-2 data (read_ICESat2, no decimation) for a set of blocks

    Contiguous runs of blocks along each row are read together.
    """
    D = []
    blocks = sorted(blocks, key=lambda b: (b[1], b[0]))
    runs = []
    for ix, iy in blocks:
        if runs and runs[-1][2] == iy and runs[-1][1] == ix - 1:
            runs[-1][1] = ix
        else:
            runs.append([ix, ix, iy])
    for ix0, ix1, iy in runs:
        xy0 = [(ix0 + ix1 + 1)/2*block_size, (iy + 0.5)*block_size]
        W = {'x': (ix1 - ix0 + 1)*block_size, 'y': block_size}
        # read_ICESat2 removes the cycles outside t_range from its list
        Di = read_ICESat2(xy0, W, list(gI_files), t_range=t_range, blockmedian_scale=None)
        D += [jj for jj in Di if jj is not None]
    if len(D) == 0:
        return None
    return pc.data().from_list(D)


def block_stats_for_DEM(DEM_file, IS2_gI_files, mask, block_size=2.e4, dt_max=1.,
                        min_t_span=0.25, pgc_url_file=None, decimate_DEM=4, EPSG=None,
                        VERBOSE=False):
    """
    Block statistics (one dict per block) of the misfit between ICESat-2 and one DEM

    Parameters
    ----------
    DEM_file : str
        geotif, band 1 is the elevation
    IS2_gI_files : list of str
        ICESat-2 ATL06 GeoIndex files, or the root of an ATL06T database (read with read_ICESat2)
    mask : mask_reader or None
        the area in which the misfit is calculated (e.g. grounded ice); None for everywhere
    block_size : float
    dt_max : float
        ICESat-2 data within dt_max years of the DEM time are used
    min_t_span : float
        dh_dt is fit only if the data in a block span at least this many years
    decimate_DEM : int
        DEM pixels sampled to find the blocks and their areas
    EPSG : str or int, optional
        the DEM's EPSG code, recorded in the output; default: read from the DEM

    Returns
    -------
    rows : list of dict
    info : dict
        DEM name, time, time source, EPSG code
    """
    t_DEM, _, time_source = DEM_acquisition_time(DEM_file, pgc_url_file=pgc_url_file, VERBOSE=VERBOSE)
    info = {'DEM': os.path.basename(DEM_file), 't_DEM': float(t_DEM), 't_DEM_source': time_source,
            'EPSG': str(EPSG) if EPSG is not None else DEM_EPSG(DEM_file), 'block_size': block_size, 'dt_max': dt_max}
    DEM = pc.grid.data().from_geotif(DEM_file, bands=[1])
    if DEM.z.ndim == 3:
        DEM.z = DEM.z[:, :, 0]
    if DEM.z.size == 0 or not np.any(np.isfinite(DEM.z)):
        return [], info
    if mask is not None:
        pad = 1000
        M = mask.read([[DEM.x[0] - pad, DEM.x[-1] + pad], [np.min(DEM.y) - pad, np.max(DEM.y) + pad]], t=t_DEM)
    else:
        M = None
    # blocks with valid DEM data inside the mask, and their DEM area
    xg, yg = np.meshgrid(DEM.x[::decimate_DEM], DEM.y[::decimate_DEM])
    valid = np.isfinite(DEM.z[::decimate_DEM, ::decimate_DEM])
    if M is not None:
        valid &= in_mask(M, xg, yg)
    if not np.any(valid):
        return [], info
    pixel_area = (np.abs(DEM.x[1] - DEM.x[0])*decimate_DEM)**2/1.e6
    bx, by = block_ids(xg[valid], yg[valid], block_size)
    blocks, area = np.unique(np.c_[bx, by], axis=0, return_counts=True)
    area = dict(zip(map(tuple, blocks), area*pixel_area))

    IS2 = read_IS2_for_blocks(list(area.keys()), block_size, IS2_gI_files, [t_DEM - dt_max, t_DEM + dt_max])
    if IS2 is not None:
        IS2.index(np.isfinite(IS2.z))
        if M is not None:
            IS2.index(in_mask(M, IS2.x, IS2.y))
        IS2.assign(r=IS2.z - DEM.interp(IS2.x, IS2.y))
        IS2.index(np.isfinite(IS2.r))
        ibx, iby = block_ids(IS2.x, IS2.y, block_size)
    rows = []
    for (ix, iy), this_area in area.items():
        row = {'xmin': ix*block_size, 'ymin': iy*block_size,
               'xmax': (ix + 1)*block_size, 'ymax': (iy + 1)*block_size,
               'DEM_area_km2': float(this_area)}
        if IS2 is not None:
            ii = (ibx == ix) & (iby == iy)
            row.update(block_fit(IS2.r[ii], IS2.time[ii], t_DEM, min_t_span=min_t_span))
        else:
            row.update(block_fit(np.zeros(0), np.zeros(0), t_DEM))
        rows.append(row)
    return rows, info


def _json_val(v):
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def write_geojson(rows, info, out_file):
    """One feature per block; the DEM's information is in each feature's properties"""
    features = []
    for row in rows:
        x0, y0, x1, y1 = row['xmin'], row['ymin'], row['xmax'], row['ymax']
        props = {**{k: _json_val(v) for k, v in info.items()}, **{k: _json_val(v) for k, v in row.items()}}
        features.append({'type': 'Feature',
                         'geometry': {'type': 'Polygon',
                                      'coordinates': [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]},
                         'properties': props})
    out = {'type': 'FeatureCollection',
           'crs': {'type': 'name', 'properties': {'name': f"urn:ogc:def:crs:EPSG::{info['EPSG']}"}},
           # recorded here too, so that a DEM without blocks still says what was done
           'DEM': info,
           'features': features}
    with open(out_file, 'w') as fh:
        json.dump(out, fh)


def geojson_filename(DEM_file, out_dir=None):
    base = re.sub(r'(_dem_filt)?\.tif$', '', os.path.basename(DEM_file))
    if out_dir is None:
        out_dir = os.path.dirname(DEM_file)
    return os.path.join(out_dir, base + SUFFIX)


def collect(geojson_files, out_file=None):
    """
    Gather per-DEM GeoJSON files into one GeoDataFrame (written as GeoParquet if out_file is given)

    Columns: DEM, DEM_2m (the 2-m name used to match DEMs), t_DEM, block bounds and statistics
    """
    import geopandas as gpd
    from shapely.geometry import box
    rows = []
    EPSG = None
    for file in geojson_files:
        with open(file) as fh:
            G = json.load(fh)
        for feature in G['features']:
            rows.append(feature['properties'])
        if EPSG is None and 'DEM' in G:
            EPSG = G['DEM'].get('EPSG')
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return None
    # files written before 2026-12-17 called RDE_0 'RDE'
    if 'RDE' in df.columns:
        old = df['RDE'].notna()
        df['RDE_0'] = df['RDE_0'].where(~old, df['RDE']) if 'RDE_0' in df.columns else df['RDE']
        df = df.drop(columns='RDE')
    for field in STAT_FIELDS:
        df[field] = pd.to_numeric(df[field])
    df['DEM_2m'] = [get_2m_filename(jj) for jj in df.DEM]
    gdf = gpd.GeoDataFrame(df, geometry=[box(*jj) for jj in zip(df.xmin, df.ymin, df.xmax, df.ymax)],
                           crs=f'EPSG:{EPSG}' if EPSG is not None else None)
    if out_file is not None:
        gdf.to_parquet(out_file)
    return gdf


class DEMBlockScreen:
    """
    Removes DEM data in blocks that fail tests on their ICESat-2 misfit statistics

    A block is judged if it has at least N_min ICESat-2 points.  A judged block
    is bad if any of these tests (those that are not None) fails:
        RDE > RDE_max
        N_points_edited/N_points > f_edited_max
        RDE > RDE_rel_floor and RDE > RDE_rel_max * (the median RDE of the
            judged blocks of other DEMs, from other dates, in the same block),
            if there are at least rel_N_others of those
    The relative test compares a DEM with the other DEMs in the same place, so
    that rough terrain or fast change, which raise the RDE of every DEM, do not
    by themselves reject DEM data.  Blocks that are not judged, and DEMs or blocks
    without statistics, are kept.

    RDE_field is the column used as the RDE: 'RDE' (the default: in the
    blocks tables of fit_DEM_bias, the RDE after the fit of the DEM's bias)
    or 'RDE_0' (the RDE about an offset and a rate in each block, from
    DEM_block_stats, or in fit_DEM_bias's tables).  DEMs are matched by the
    tables' key column (the 2-m name) if they have one, by the 2-m name of
    their DEM column otherwise.

    bounds ([[xmin, xmax], [ymin, ymax]]), if given, limits the statistics read
    to the blocks that overlap it.
    """
    def __init__(self, files=None, RDE_max=None, f_edited_max=None, N_min=50,
                 RDE_rel_max=None, RDE_rel_floor=0.5, rel_N_others=2, bounds=None, RDE_field='RDE',
                 VERBOSE=True):
        self.RDE_field = RDE_field
        self.RDE_max = RDE_max
        self.f_edited_max = f_edited_max
        self.N_min = N_min
        self.RDE_rel_max = RDE_rel_max
        self.RDE_rel_floor = RDE_rel_floor
        self.rel_N_others = rel_N_others
        self.bounds = bounds
        self.VERBOSE = VERBOSE
        self.bad = {}
        self.block_size = None
        self.files = []
        self.removed = {}
        if files is not None:
            self.read(files)

    def read(self, files):
        if isinstance(files, str):
            files = files.split(',')
        expanded = []
        for jj in files:
            expanded += sorted(glob.glob(jj))
        self.files = expanded
        import pyarrow.parquet as pq
        cols = ['DEM', 'xmin', 'ymin', 'xmax', 'ymax', 'N_points', 'N_points_edited']
        frames = []
        for f in expanded:
            names = pq.read_schema(f).names
            if self.RDE_field not in names:
                raise ValueError(f'DEMBlockScreen: {f} has no {self.RDE_field} column (its RDE columns: '
                                 f'{[jj for jj in names if jj.startswith("RDE")]}); choose one with RDE_field')
            dfi = pd.read_parquet(f, columns=cols + [self.RDE_field] + (['key'] if 'key' in names else []))
            dfi = dfi.rename(columns={self.RDE_field: 'RDE'})
            if 'key' in dfi.columns:
                dfi = dfi.rename(columns={'key': 'DEM_2m'})
            else:
                dfi['DEM_2m'] = [get_2m_filename(jj) for jj in dfi.DEM]
            frames.append(dfi)
        if len(frames) == 0:
            return self
        df = pd.concat(frames, ignore_index=True)
        if self.bounds is not None:
            (x0, x1), (y0, y1) = self.bounds
            df = df[(df.xmax > x0) & (df.xmin < x1) & (df.ymax > y0) & (df.ymin < y1)]
        # the same DEM can be listed in more than one directory
        df = df.drop_duplicates(subset=['DEM_2m', 'xmin', 'ymin']).reset_index(drop=True)
        if self.RDE_rel_max is not None:
            df['RDE_others'], df['N_others'] = self.others(df)
        bad = self.test(df)
        df = df[bad]
        if len(df) > 0:
            sizes = np.unique(df.xmax - df.xmin)
            if sizes.size > 1:
                raise ValueError(f'DEMBlockScreen: the block statistics have different block sizes: {sizes}')
            self.block_size = float(sizes[0])
        for key, dfi in df.groupby('DEM_2m'):
            ids = set(zip(np.round(dfi.xmin/self.block_size).astype(int),
                          np.round(dfi.ymin/self.block_size).astype(int)))
            self.bad[key] = self.bad.get(key, set()) | ids
        if self.VERBOSE:
            print(f'DEMBlockScreen: {len(df)} bad blocks in {len(self.bad)} DEMs, from {len(expanded)} files')
        return self

    def others(self, df):
        """
        For each block of each DEM: the median RDE of the judged blocks of other DEMs
        (acquired on other dates) at the same place, and their number
        """
        date = df.DEM.str.extract(r'_(\d{8})_', expand=False).fillna(df.DEM).values
        judged = (df.N_points >= self.N_min).values & np.isfinite(df.RDE.values)
        med = np.full(len(df), np.nan)
        n = np.zeros(len(df), dtype=int)
        for _, ii in df.groupby(['xmin', 'ymin']).indices.items():
            if ii.size < 2:
                continue
            for i in ii:
                o = ii[judged[ii] & (date[ii] != date[i])]
                n[i] = o.size
                if o.size > 0:
                    med[i] = np.median(df.RDE.values[o])
        return med, n

    def test(self, df):
        """True for the bad blocks of a table of block statistics"""
        judged = df.N_points >= self.N_min
        bad = np.zeros(len(df), dtype=bool)
        if self.RDE_max is not None:
            bad |= (df.RDE > self.RDE_max).values
        if self.f_edited_max is not None:
            bad |= (df.N_points_edited/df.N_points.clip(lower=1) > self.f_edited_max).values
        if self.RDE_rel_max is not None:
            if 'RDE_others' not in df:
                df = df.assign(**dict(zip(['RDE_others', 'N_others'], self.others(df))))
            bad |= ((df.RDE > self.RDE_rel_floor) & (df.N_others >= self.rel_N_others)
                    & (df.RDE > self.RDE_rel_max*df.RDE_others)).values
        return bad & judged.values

    def keep(self, filename, x, y):
        """False for points of DEM filename in its bad blocks"""
        try:
            key = get_2m_filename(filename)
        except AttributeError:
            key = None
        if key not in self.bad:
            return np.ones(np.shape(x), dtype=bool)
        ix, iy = block_ids(np.asarray(x), np.asarray(y), self.block_size)
        bad_ids = np.array(sorted(self.bad[key]))
        out = ~(np.isin(ix, bad_ids[:, 0]) & np.isin(iy, bad_ids[:, 1]))
        # the test above is a box test on the bad x and y ids: refine it to the bad blocks
        maybe = np.flatnonzero(~out)
        if maybe.size > 0:
            out[maybe] = [(a, b) not in self.bad[key] for a, b in zip(ix[maybe], iy[maybe])]
        return out

    def apply(self, D):
        """Remove the data in bad blocks from DEM data objects (with a filename attribute) in place"""
        for Di in D:
            keep = self.keep(Di.filename, Di.x, Di.y)
            if not np.all(keep):
                self.removed[os.path.basename(Di.filename)] = int(np.sum(~keep))
                Di.index(keep)
        return [Di for Di in D if Di.size > 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     fromfile_prefix_chars='@')
    parser.add_argument('DEM_files', nargs='*', help='DEM geotifs (32-m versions)')
    parser.add_argument('--DEM_list', type=str, help='file listing DEM files, one per line')
    parser.add_argument('--IS2_GI_files', type=str, help='glob for the ICESat-2 ATL06 GeoIndex files, or the root of an ATL06T GeoParquet database')
    parser.add_argument('--mask_file', type=str, help='mask raster: misfits are calculated where it equals --mask_keep_val')
    parser.add_argument('--mask_keep_val', type=float, default=1)
    parser.add_argument('--mask_band', type=str, default='1',
                        help="mask band (from 1), or nearest:T0:T1 for one band per time from T0 to T1")
    parser.add_argument('--block_size', type=float, default=2.e4)
    parser.add_argument('--dt_max', type=float, default=1., help='ICESat-2 data within dt_max years of the DEM')
    parser.add_argument('--min_t_span', type=float, default=0.25)
    parser.add_argument('--pgc_url_file', type=str)
    parser.add_argument('--EPSG', type=str, help="the DEMs' EPSG code (default: read from each DEM)")
    parser.add_argument('--out_dir', type=str, help='directory for the GeoJSON files (default: next to each DEM)')
    parser.add_argument('--replace', action='store_true', help='recalculate DEMs whose GeoJSON file exists')
    parser.add_argument('--collect', type=str, help='gather the GeoJSON files in this directory into a GeoParquet file')
    parser.add_argument('--out_file', type=str, help='GeoParquet file for --collect (default DIR/DEM_block_stats.parquet)')
    parser.add_argument('--verbose', '-v', action='store_true')
    args = parser.parse_args()

    if args.collect is not None:
        out_file = args.out_file or os.path.join(args.collect, 'DEM_block_stats.parquet')
        files = sorted(glob.glob(os.path.join(args.collect, '*' + SUFFIX)))
        gdf = collect(files, out_file=out_file)
        n = 0 if gdf is None else len(gdf)
        print(f'collected {len(files)} DEMs, {n} blocks into {out_file}')
        return

    DEM_files = list(args.DEM_files)
    if args.DEM_list is not None:
        with open(args.DEM_list) as fh:
            DEM_files += [jj.strip() for jj in fh if len(jj.strip()) > 0 and not jj.startswith('#')]
    gI_files = sorted(glob.glob(args.IS2_GI_files))
    mask = None
    if args.mask_file is not None:
        band = args.mask_band if args.mask_band.startswith('nearest') else int(args.mask_band)
        mask = mask_reader(args.mask_file, keep_val=args.mask_keep_val, band=band)
    if args.out_dir is not None and not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir, exist_ok=True)
    for DEM_file in DEM_files:
        out_file = geojson_filename(DEM_file, args.out_dir)
        if os.path.isfile(out_file) and not args.replace:
            continue
        try:
            rows, info = block_stats_for_DEM(DEM_file, gI_files, mask, block_size=args.block_size,
                                             dt_max=args.dt_max, min_t_span=args.min_t_span,
                                             pgc_url_file=args.pgc_url_file, EPSG=args.EPSG,
                                             VERBOSE=args.verbose)
        except Exception as e:
            print(f'DEM_block_stats: {DEM_file}: {e}')
            continue
        write_geojson(rows, info, out_file)
        if args.verbose:
            print(f'{os.path.basename(DEM_file)}: {len(rows)} blocks')


if __name__ == '__main__':
    main()
