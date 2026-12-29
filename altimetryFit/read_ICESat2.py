#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 15:00:05 2019

@author: ben
"""
import numpy as np
from .check_ATL06_hold_list import read_ATL06_hold_files as read_hold_files
from .decimation_mask import in_no_decimation_mask
from .sensors import laser_key
#from PointDatabase.geo_index import geo_index
#from PointDatabase.point_data import point_data
#from PointDatabase.ATL06_filters import segDifferenceFilter
import pointCollection as pc
import os
import datetime
import json
import re
from importlib import resources

def select_gIs_by_cycle(gI_files, time_range):
    calendar_file = os.path.join(str(resources.files('altimetryFit')), 'package_data', 'IS2_calendar.json')
    with open(calendar_file,'r') as fh:
        is2c = json.load(fh)
    # start dates of cycles 1, 2, ... N
    cycle_start = np.array([datetime.datetime(*jj) for jj in is2c.values()])
    # dates (UTC) of the time range: time = 2018 + (days since 2018-01-01 + 0.5)/365.25
    # (see read_ICESat2), so the half day is subtracted
    date_range = [datetime.datetime(2018, 1, 1) + datetime.timedelta(days = (jj-2018)*365.25 - 0.5)
                  for jj in time_range]
    # first and last cycles, inclusive: a date is in the cycle whose number is the
    # count of cycle starts on or before it (0 before cycle 1).  The calendar can
    # end before the data do: a date after its last start is in cycle N or later,
    # so a time range that ends after that start includes every later cycle.
    cycles = [int(np.sum(cycle_start <= jj)) for jj in date_range]
    if cycle_start[-1] <= date_range[1]:
        cycles[1] = np.inf
    cycle_re = re.compile(r'cycle_(\d+)')
    for gI_file in gI_files.copy():
        try:
            this_cycle = int(cycle_re.search(gI_file).group(1))
            if this_cycle < cycles[0]  or this_cycle > cycles[1]:
                gI_files.remove(gI_file)
        except Exception:
            pass

# ATL06 fields read_ICESat2 reads (see ICESat2_read_fields):
# - ATL06_EDIT_FIELDS, always: the height, time, and error, the edits (segment-difference filter, quality summary)
#   and sigma_corr (slopes), and the track reconstruction (rgt, cycle_number, BP, LR)
# - ATL06_CPLX_FIELDS with a cplx_accept_threshold: the edit of segments in 10-km bins with few good segments
# - x_atc with a blockmedian_scale, segment_id with remove_overlap
# - fields to return: those of its fields argument, ATL06_DEFAULT_FIELDS if it is None
# Before 2026-12-17 it also read sigma_geo_h, tide_ocean, and valid, and segment_id without remove_overlap, but
# returned none of them.
ATL06_EDIT_FIELDS = ['delta_time', 'h_li', 'h_li_sigma', 'atl06_quality_summary', 'dh_fit_dx', 'dh_fit_dy',
                     'rgt', 'cycle_number', 'BP', 'LR']
ATL06_CPLX_FIELDS = ['n_fit_photons', 'w_surface_window_final', 'snr_significance']
ATL06_DEFAULT_FIELDS = ['spot', 'seg_azimuth', 'ref_azimuth', 'ref_coelv']
# the fields read_ICESat2 returns whatever its fields argument, and the order of the returned fields
ICESat2_OUTPUT_FIELDS = ['x', 'y', 'z', 'time', 'delta_time', 'sigma', 'sigma_corr', 'sigma_corr_base', 'rgt',
                         'cycle', 'spot', 'sensor', 'BP', 'LR', 'ref_coelv', 'ref_azimuth', 'seg_azimuth', 'h_li']
# the ATL06 granule group of each field, for reads of granules (read_ICESat2 with tiled=False); the tile and
# ATL06T readers use the names alone
ATL06_GROUPS = {
    None: ['delta_time', 'h_li', 'h_li_sigma', 'latitude', 'longitude', 'atl06_quality_summary', 'segment_id',
           'sigma_geo_h'],
    'fit_statistics': ['dh_fit_dx', 'dh_fit_dx_sigma', 'dh_fit_dy', 'h_mean', 'h_rms_misfit', 'h_robust_sprd',
                       'n_fit_photons', 'signal_selection_source', 'snr_significance', 'w_surface_window_final'],
    'geophysical': ['bsnow_conf', 'bsnow_h', 'cloud_flg_asr', 'cloud_flg_atm', 'dac', 'r_eff', 'tide_ocean'],
    'ground_track': ['x_atc', 'y_atc', 'seg_azimuth', 'ref_azimuth', 'ref_coelv', 'sigma_geo_at', 'sigma_geo_r',
                     'sigma_geo_xt'],
    'orbit_info': ['rgt', 'cycle_number'],
    'derived': ['valid', 'BP', 'LR', 'spot']}


def ICESat2_read_fields(fields=None, cplx_accept_threshold=0., blockmedian_scale=None, remove_overlap=False):
    """
    the ATL06 fields read_ICESat2 reads with these arguments (in order, without repeats): ATL06_EDIT_FIELDS,
    ATL06_CPLX_FIELDS if cplx_accept_threshold > 0, x_atc with a blockmedian_scale, segment_id with
    remove_overlap, and fields (ATL06_DEFAULT_FIELDS if None)
    """
    out = list(ATL06_EDIT_FIELDS)
    if cplx_accept_threshold > 0:
        out += ATL06_CPLX_FIELDS
    if blockmedian_scale is not None:
        out += ['x_atc']
    if remove_overlap:
        out += ['segment_id']
    out += list(ATL06_DEFAULT_FIELDS if fields is None else fields)
    return list(dict.fromkeys(out))


def ICESat2_output_fields(fields=None):
    """
    the fields read_ICESat2 returns (before x_epoch and y_epoch): ICESat2_OUTPUT_FIELDS, without the
    ATL06_DEFAULT_FIELDS that are not in fields if fields is given, and with the other fields of fields
    """
    if fields is None:
        return list(ICESat2_OUTPUT_FIELDS)
    fields = list(fields)
    out = [f for f in ICESat2_OUTPUT_FIELDS if f not in ATL06_DEFAULT_FIELDS or f in fields]
    return list(dict.fromkeys(out + fields))


def ATL06_field_dict(fields):
    """
    fields as a dict of lists by ATL06 granule group (ATL06_GROUPS); a ValueError for a field whose group is not
    known
    """
    group_of = {f: g for g, names in ATL06_GROUPS.items() for f in names}
    unknown = [f for f in fields if f not in group_of]
    if unknown:
        raise ValueError(f'read_ICESat2: the ATL06 group of {unknown} is not known (ATL06_GROUPS): give them only '
                         'for tiles or an ATL06T database')
    out = {}
    for f in fields:
        out.setdefault(group_of[f], []).append(f)
    return out


# fields read from an ATL06T database (altimetryData.atl06t) by default (read_ATL06T): those read_ICESat2 reads
# with its default fields, a cplx_accept_threshold and a blockmedian_scale.  The tile reader also reads latitude
# and longitude, which ATL06T does not store (x and y come from its geometry)
ATL06T_FIELDS = ICESat2_read_fields(cplx_accept_threshold=1., blockmedian_scale=1.)


def ATL06T_source(archive):
    """
    the dict {"root": ROOT, "version": VERSION, "exclude_incomplete": bool} for an ATL06T database given as its
    root directory or as such a dict (with defaults for the missing keys).  VERSION is 'current' (the default), a
    version name (e.g. v2026-12-16), or a pin name (ROOT/pins/NAME).
    """
    if isinstance(archive, (str, os.PathLike)):
        archive = {'root': str(archive)}
    if 'root' not in archive:
        raise ValueError(f'an ATL06T database needs a root: {archive}')
    return {'version': 'current', 'exclude_incomplete': False, **archive}


def is_ATL06T_root(path):
    """True for the root of an ATL06T database (a directory holding 'current' or version directories)"""
    return isinstance(path, str) and os.path.isdir(path) and \
        (os.path.lexists(os.path.join(path, 'current')) or os.path.isfile(os.path.join(path, 'version.json')))


# the ATL06T database of each hemisphere: its subdirectory in a release directory (e.g.
# /Volumes/ice1/ben/ATL06T/007/{Arctic,Antarctic}), and its CRS
ATL06T_HEMISPHERES = {1: ('Arctic', 'EPSG:3413'), -1: ('Antarctic', 'EPSG:3031')}


def ATL06T_for_hemisphere(archive, hemisphere):
    """
    the ATL06T source (as ATL06T_source gives it) for a hemisphere (1: Arctic, -1: Antarctic).  Its root may be
    an ATL06T database, or a release directory holding one database for each hemisphere (in its Arctic and
    Antarctic subdirectories).  Raises ValueError if there is no database for the hemisphere, or if the
    database's CRS is not the hemisphere's.
    """
    from altimetryData import atl06t
    src = ATL06T_source(archive)
    if hemisphere not in ATL06T_HEMISPHERES:
        raise ValueError(f'hemisphere must be 1 or -1, not {hemisphere}')
    region, crs = ATL06T_HEMISPHERES[hemisphere]
    if not is_ATL06T_root(src['root']) and is_ATL06T_root(os.path.join(src['root'], region)):
        src['root'] = os.path.join(src['root'], region)
    if not is_ATL06T_root(src['root']):
        raise ValueError(f"no ATL06T database for the {region} in {src['root']}")
    db_crs = atl06t.read_version(src['root'], src['version']).get('crs')
    if db_crs != crs:
        raise ValueError(f"the ATL06T database {src['root']} is in {db_crs}, not in {crs} (hemisphere {hemisphere})")
    return src


def pin_ATL06T_version(geoIndex_dict, key='ICESat2_ATL06T'):
    """
    replace 'current' (or a pin name) in the ATL06T entry of a geoIndex dict by the version it points to now, so
    that every read of a run uses one version and the run records which; returns the version name, or None if
    the dict has no ATL06T entry
    """
    if geoIndex_dict is None or key not in geoIndex_dict:
        return None
    from altimetryData import atl06t
    src = ATL06T_source(geoIndex_dict[key])
    src['version'] = os.path.basename(atl06t.resolve(src['root'], src['version']))
    geoIndex_dict[key] = src
    return src['version']


def _footprint_grid(footprint):
    """the cell centers (x, y), spacings (dx, dy), and wanted-cell mask of a footprint grid"""
    fx, fy = np.asarray(footprint.x, dtype=float), np.asarray(footprint.y, dtype=float)
    if fx.size < 2 or fy.size < 2:
        raise ValueError('a footprint grid needs at least two columns and two rows')
    z = np.asarray(footprint.z, dtype=float)
    return fx, fy, fx[1]-fx[0], fy[1]-fy[0], np.isfinite(z) & (z != 0)


def in_footprint(footprint, x, y):
    """
    whether each point (x, y) is in a wanted cell of a footprint: a pointCollection.grid.data whose cells with
    finite, nonzero z are wanted
    """
    fx, fy, dx, dy, want = _footprint_grid(footprint)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    out = np.zeros(x.shape, dtype=bool)
    ok = np.isfinite(x) & np.isfinite(y)
    col = np.zeros(x.shape, dtype=int)
    row = np.zeros(x.shape, dtype=int)
    col[ok] = np.round((x[ok] - fx[0])/dx).astype(int)
    row[ok] = np.round((y[ok] - fy[0])/dy).astype(int)
    ok &= (col >= 0) & (col < fx.size) & (row >= 0) & (row < fy.size)
    out[ok] = want[row[ok], col[ok]]
    return out


def footprint_points(footprint, spacing=500.):
    """points sampling the wanted cells of a footprint, at most `spacing` apart, edges included"""
    fx, fy, dx, dy, want = _footprint_grid(footprint)
    rows, cols = np.nonzero(want)
    n = int(np.ceil(max(abs(dx), abs(dy))/spacing))
    o = np.linspace(-0.5, 0.5, n+1)
    ox, oy = np.meshgrid(o*dx, o*dy)
    return ((fx[cols][:, None] + ox.ravel()[None, :]).ravel(),
            (fy[rows][:, None] + oy.ravel()[None, :]).ravel())


def read_ATL06T(xy0, W, archive, t_range=None, threads=4, footprint=None, fields=None):
    """
    ATL06 segments within the box of width W centered on xy0 (and within t_range, decimal years, if given) from an
    ATL06T GeoParquet database (altimetryData.atl06t), as a pointCollection.data with x, y, and fields (default
    ATL06T_FIELDS), like the tile reader: every field float64, NaN where ATL06T holds an integer fill value.  With
    a footprint (see read_ICESat2), only the S2 level-12 cells that meet it, and their neighbours, are read.
    Returns (data or None, version name)
    """
    from altimetryData import atl06t
    src = ATL06T_source(archive)
    bbox = (xy0[0]-W['x']/2, xy0[1]-W['y']/2, xy0[0]+W['x']/2, xy0[1]+W['y']/2)
    cells = None
    if footprint is not None:
        epsg = int(atl06t.read_version(src['root'], src['version'])['crs'].split(':')[1])
        cells = atl06t.cells_for_points(*footprint_points(footprint), epsg)
    columns = list(ATL06T_FIELDS if fields is None else fields)
    D, info = atl06t.read_box(src['root'], bbox=bbox, time_range=t_range, columns=columns,
                              version=src['version'], exclude_incomplete=src['exclude_incomplete'],
                              threads=threads, as_pointCollection=False, return_info=True, cells=cells)
    if D['x'].size == 0:
        return None, info['version']
    out = {}
    for field, val in D.items():
        val = np.asarray(val)
        if field in atl06t.COLUMN_NAMES and np.issubdtype(val.dtype, np.integer):
            fill = atl06t.INTEGER_FILL[str(atl06t.SCHEMA.field(field).type)]
            out[field] = np.where(val == fill, np.nan, val.astype(np.float64))
        else:
            out[field] = val.astype(np.float64)
    return pc.data().from_dict(out), info['version']


def segDifferenceFilter(D6, tol=2, setValid=True, toNaN=False, subset=False):
    dAT=20.
    if D6.h_li.shape[0] < 3:
        mask=np.ones_like(D6.h_li, dtype=bool)
        return mask
    EPplus=D6.h_li + dAT*D6.dh_fit_dx
    EPminus=D6.h_li - dAT*D6.dh_fit_dx
    segDiff=np.zeros_like(D6.h_li)
    if len(D6.h_li.shape)>1:
        segDiff[0:-1,:]=np.abs(EPplus[0:-1,:]-D6.h_li[1:, :])
        segDiff[1:,:]=np.maximum(segDiff[1:,:], np.abs(D6.h_li[0:-1,:]-EPminus[1:,:]))
    else:
        segDiff[0:-1]=np.abs(EPplus[0:-1]-D6.h_li[1:])
        segDiff[1:]=np.maximum(segDiff[1:], np.abs(D6.h_li[0:-1]-EPminus[1:]))
    mask=segDiff<tol
    if setValid:
        D6.valid=D6.valid & mask
    if toNaN:
        D6.h_li[mask==0]=np.nan
    if subset:
        D6.index(np.any(mask==1, axis=1))

    return mask


# Track handling for read_ICESat2: the segments are sorted by track and numbered by track, and the edits, the
# along-track blockmedian and sigma_corr work on whole arrays.  Until 2026-12-18 read_ICESat2 split the data into
# one object per track (pointCollection.reconstruct_ATL06_tracks) and looped over the tracks; the results are the
# same (but for the choice among equal heights in a blockmedian bin), and the tracks, and the segments in each
# track, come out in the same order, but in one object.

def _value_codes(vals):
    '''
    Integer codes for vals that keep their order, and the number of codes: integral values (the ATL06 cycle, rgt
    and beam numbers) offset from their minimum, other values ranked with np.unique.
    '''
    vals = np.asarray(vals).ravel()
    if vals.size == 0:
        return np.zeros(0, dtype=np.int64), 1
    v0, v1 = np.min(vals), np.max(vals)
    if np.isfinite(v0) and np.isfinite(v1) and v1 - v0 < vals.size:
        codes = (vals - v0).astype(np.int64)
        if np.array_equal(codes, vals - v0):
            return codes, int(v1 - v0) + 1
    u, codes = np.unique(vals, return_inverse=True)
    return codes.astype(np.int64).ravel(), len(u)


def ATL06_track_order(D, index=None):
    '''
    The order that sorts ATL06 segments by track and by time within each track, and the track number of each
    sorted segment (of the segments D[index], if an index is given)

    A track is one beam of one reference ground track in one cycle: (cycle_number, rgt, BP, LR).  The tracks are
    numbered from 0 in the order of those values (that of pointCollection.reconstruct_ATL06_tracks's list), the
    segments of a track sorted by delta_time.

    Returns
    -------
    order : numpy int array
        D[order] (D[index[order]]) holds the sorted segments
    track : numpy int array
        the track number of each sorted segment (nondecreasing)
    '''
    def get(field):
        vals = np.asarray(getattr(D, field)).ravel()
        return vals if index is None else vals[index]
    key, n_key = np.zeros(D.size if index is None else len(index), dtype=np.int64), 1
    for field in ('cycle_number', 'rgt', 'BP', 'LR'):
        codes, n = _value_codes(get(field))
        if n_key*n >= 2**62:
            _, key = np.unique(key, return_inverse=True)
            key, n_key = key.astype(np.int64).ravel(), int(np.max(key)) + 1
        key, n_key = key*n + codes, n_key*n
    order = np.lexsort((get('delta_time'), key))
    key = key[order]
    track = np.cumsum(np.r_[False, key[1:] != key[:-1]]) if key.size else np.zeros(0, dtype=np.int64)
    return order, track


def track_seg_difference(h_li, dh_fit_dx, track, dAT=20.):
    '''
    segDifferenceFilter's statistic for segments sorted by track (ATL06_track_order): the largest misfit of a
    segment's neighbours in its track to its along-track fit, projected dAT along track (the first and last
    segments of a track have one neighbour).  Returns the statistic and a mask of the segments of tracks with
    fewer than three segments, which segDifferenceFilter accepts whatever the statistic.
    '''
    seg_diff = np.zeros(h_li.shape, dtype=np.float64)
    counts = np.bincount(track) if track.size else np.zeros(0, dtype=int)
    short = counts[track] < 3
    if h_li.size < 2:
        return seg_diff, short
    same = track[1:] == track[:-1]
    EPplus = h_li + dAT*dh_fit_dx
    EPminus = h_li - dAT*dh_fit_dx
    seg_diff[0:-1] = np.where(same, np.abs(EPplus[0:-1] - h_li[1:]), 0.)
    seg_diff[1:] = np.where(same, np.maximum(seg_diff[1:], np.abs(h_li[0:-1] - EPminus[1:])), seg_diff[1:])
    return seg_diff, short


def track_blockmedian_index(x_atc, z, track, scale):
    '''
    The segments pointCollection.pt_blockmedian picks in each along-track bin of each track: for segments sorted
    by track (ATL06_track_order), the bins of floor(x_atc/scale) in each track, of the segments with finite z
    (and x_atc).

    Returns two index arrays, in the order of track and bin: the segments with the median z (for an even count
    the two middle values, for an odd count the middle one twice).  Within a bin, equal z values are taken in
    their input order.
    '''
    ii = np.flatnonzero(np.isfinite(z) & np.isfinite(x_atc))
    if ii.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    # one key for (track, bin)
    x_bin, _ = _value_codes(np.floor(x_atc[ii]/scale))
    bin_key = track[ii].astype(np.int64)*(int(np.max(x_bin)) + 1) + x_bin
    order = np.lexsort((z[ii], bin_key))
    bin_key = bin_key[order]
    starts = np.flatnonzero(np.r_[True, bin_key[1:] != bin_key[:-1]])
    count = np.diff(np.r_[starts, ii.size])
    return ii[order[starts + (count - 1)//2]], ii[order[starts + count//2]]


def _pair_nanmean(a, b):
    '''np.nanmean of the pairs (a, b), in float64'''
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, (a + b)/2))


def track_nanmedian(vals, track, n_tracks):
    '''np.nanmedian of vals for each track number in range(n_tracks); NaN for a track without finite values'''
    out = np.full(n_tracks, np.nan)
    if vals.size == 0:
        return out
    order = np.lexsort((vals, track))
    v = vals[order]
    starts = np.searchsorted(track[order], np.arange(n_tracks))
    n_finite = np.bincount(track, weights=np.isfinite(vals), minlength=n_tracks).astype(int)
    has = n_finite > 0
    lo, hi = starts[has] + (n_finite[has] - 1)//2, starts[has] + n_finite[has]//2
    out[has] = (v[lo] + v[hi])/2
    return out


def read_ICESat2(xy0, W, gI_files, sensor=None, SRS_proj4=None, tiled=True, \
                 remove_overlap=False,
                 apply_hold_list=False,
                 seg_diff_tol=2, blockmedian_scale=None, cplx_accept_threshold=0.,
                 DEM_slope_bias_scale=None,
                 t_range=None, target_area=None, N_target=None,
                 no_decimation_mask=None, lagrangian_frame=None, archive=None, footprint=None, fields=None):
    '''
    Read ICESat-2 ATL06 data for a region, edit them, and decimate them along track

    fields: the ATL06 fields to return besides those always returned (x, y, z, time, delta_time, sigma,
    sigma_corr, sigma_corr_base, rgt, cycle, sensor, BP, LR, h_li).  None (the default) returns
    ATL06_DEFAULT_FIELDS (spot, seg_azimuth, ref_azimuth, ref_coelv), [] none.  Only the fields the editing
    needs and these are read (ICESat2_read_fields).  A field of a granule read (tiled=False) must be in
    ATL06_GROUPS.

    The data come from gI_files (pointCollection geoIndex files or tilingSchema json files of ATL06 tiles) or
    from an ATL06T GeoParquet database (altimetryData.atl06t): archive, given as its root directory or as
    {"root": ROOT, "version": "current" or a version or pin name, "exclude_incomplete": false}.  An entry of
    gI_files that is an ATL06T root directory is read as a database too.  Tiles and a database are not combined
    (they hold the same segments).

    footprint (a pointCollection.grid.data, optional) limits the read to the box's cells with finite, nonzero z
    (e.g. where a DEM has data, with a margin for the along-track editing): the tile reader reads only the
    10-km bins that meet the footprint, the database only the S2 level-12 cells that do (and their neighbours),
    and only the data in the footprint are kept, at their measured positions.

    The segments are edited, and with a blockmedian_scale decimated, along
    each track (one beam of one rgt in one cycle).  With N_target, the
    blockmedian scale is increased from blockmedian_scale so that about
    N_target values are returned.  With a lagrangian_frame (in a
    full-lagrangian fit; see altimetryFit.lagrangian_functions.lagrangianFrame),
    only the segments that will be in the fit's tile are used, the scale is
    set from the along-track length of their tracks, so that about N_target
    values are in the tile, and the no-decimation mask is evaluated in
    lagrangian coordinates.
    The sensor number defaults to that of ICESat2 in altimetryFit.sensors.

    Returns a list: [None] if no data are read, [] if none are left after the
    edits, otherwise one pointCollection.data with the tracks in the order of
    (cycle, rgt, BP, LR) and each track's values in along-track order (with
    a no-decimation mask, its blockmedian values, then the segments inside
    the mask).  Before 2026-12-18 the list held one object per track.
    '''
    if sensor is None:
        sensor=laser_key()['ICESat2']
    read_fields = ICESat2_read_fields(fields, cplx_accept_threshold=cplx_accept_threshold,
                                      blockmedian_scale=blockmedian_scale, remove_overlap=remove_overlap)
    output_fields = ICESat2_output_fields(fields)
    # the tile and granule readers also read the positions (ATL06T: x and y from its geometry)
    if tiled:
        tile_fields = list(dict.fromkeys(read_fields + ['latitude', 'longitude', 'x', 'y']))
    else:
        tile_fields = ATL06_field_dict(list(dict.fromkeys(read_fields + ['latitude', 'longitude'])))

    dx=1.e4
    bds={'x':np.r_[np.floor((xy0[0]-W['x']/2)/dx), np.ceil((xy0[0]+W['x']/2)/dx)+1]*dx, \
         'y':np.r_[np.floor((xy0[1]-W['y']/2)/dx), np.ceil((xy0[1]+W['y']/2)/dx)+1]*dx}
    px, py=np.meshgrid(np.arange(bds['x'][0], bds['x'][1], dx),
                       np.arange(bds['y'][0], bds['y'][1], dx))
    if footprint is not None:
        # only the tile bins (centered on multiples of dx) that meet the footprint
        fp_x, fp_y = footprint_points(footprint)
        px, py = np.unique(np.c_[np.round(fp_x/dx), np.round(fp_y/dx)]*dx, axis=0).T
    D0=[]

    gI_files = list(gI_files or [])
    archives = ([archive] if archive is not None else []) + [f for f in gI_files if is_ATL06T_root(f)]
    gI_files = [f for f in gI_files if not is_ATL06T_root(f)]
    if archives and gI_files:
        raise ValueError('read_ICESat2: give ATL06 tiles (gI_files) or an ATL06T database, not both: '
                         f'{gI_files} and {archives}')

    if t_range is not None:
        select_gIs_by_cycle(gI_files, t_range)

    for this_archive in archives:
        # a day's margin: the time range is applied exactly below (D0.time)
        t_read = None if t_range is None else [t_range[0] - 1/365.25, t_range[1] + 1/365.25]
        D_arch, version = read_ATL06T(xy0, W, this_archive, t_range=t_read, footprint=footprint,
                                       fields=read_fields)
        if D_arch is not None:
            D0 += [D_arch]
        print(f"\t read_ICESat-2: ATL06T {ATL06T_source(this_archive)['root']} version {version}: "
              f"{0 if D_arch is None else D_arch.size} segments")

    for gI_file in gI_files:
        try:
            if gI_file.endswith('.h5'):
                D0 += pc.geoIndex().from_file(gI_file).query_xy((px.ravel(), py.ravel()), fields=tile_fields)
            elif gI_file.endswith('.json'):
                tile_files = pc.tilingSchema().from_file(gI_file).filenames_for_box([bds['x'],bds['y']])
                for tile_file in tile_files:
                    #try:
                    if True:
                        D0 += [pc.indexedH5.data()\
                               .from_h5(tile_file)\
                                   .read([px.ravel(), py.ravel()], fields=tile_fields)]
                    #except Exception:
                    #    pass
        except TypeError:
            print(f"read_ICESat-2: no data from {gI_file}")

    # (one piece, e.g. from the database, is used as it is, not copied)
    D0 = D0[0] if len(D0) == 1 else pc.data().from_list(D0)
    if D0 is None or D0.size==0:
        return [None]
    if 'x' not in D0.fields:
        # granule reads (tiled=False) return latitude and longitude only
        D0.get_xy(SRS_proj4)

    # rename the h_li field to 'z', and set time to the year
    # note that the extra half day is needed because 2018 is in between two leap years
    # this means that time is years after Y2K + 2000
    D0.assign({'z': D0.h_li,
               'time':D0.delta_time/24/3600/365.25+2018.+0.5/365.25,
              'sigma':D0.h_li_sigma,
              'cycle':D0.cycle_number})

    # the segments in t_range, in the requested region (and footprint), and with remove_overlap the even
    # segment_ids
    keep = (D0.x>xy0[0]-W['x']/2) & (D0.x<xy0[0]+W['x']/2) & (D0.y>xy0[1]-W['y']/2) & (D0.y<xy0[1]+W['y']/2)
    if t_range is not None:
        keep &= (D0.time >= t_range[0]) & (D0.time <= t_range[1])
    if footprint is not None:
        keep[keep] = in_footprint(footprint, D0.x[keep], D0.y[keep])
    if remove_overlap:
        keep &= np.mod(D0.segment_id, 2)==0
    if not np.any(keep):
        return [None]

    # sort the segments by track (one beam of one rgt in one cycle) and by time in each track, and number the
    # tracks: the edits compare neighbouring segments of a track, the blockmedian bins x_atc in each track, and
    # sigma_corr comes from each track's slopes.  The selection and the sort are one copy of each field.
    keep = np.flatnonzero(keep)
    order, track = ATL06_track_order(D0, index=keep)
    D0.index(keep[order])
    del keep, order
    n_tracks = int(track[-1]) + 1
    if np.may_share_memory(D0.z, D0.h_li):
        # z is edited below, h_li is returned unedited
        D0.z = D0.z.copy()

    if N_target is not None and lagrangian_frame is None:
        # approximate expected count based on blockmedian scale:
        L_track = n_tracks*W['x']
        blockmedian_scale = np.maximum(blockmedian_scale, L_track/N_target)
        print(f'\t read_ICESat-2: IS2 blockmedian scale = {np.round(blockmedian_scale)}')

    if apply_hold_list:
        # remove the held (cycle, rgt) granules, and the tracks with fewer than two segments
        held = np.array(sorted({(int(item[0]), int(item[1])) for item in read_hold_files()}),
                        dtype=np.int64).reshape(-1, 2)
        cycle_rgt = D0.cycle_number.astype(np.int64)*10000 + D0.rgt.astype(np.int64)
        keep = ~np.isin(cycle_rgt, held[:, 0]*10000 + held[:, 1]) & (np.bincount(track)[track] >= 2)
        D0.index(keep)
        track = track[keep]
        if D0.size == 0:
            return []

    # edits: the segment-difference test and the ATL06 quality summary
    seg_diff, short = track_seg_difference(D0.h_li, D0.dh_fit_dx, track)
    valid = short | (seg_diff < seg_diff_tol)
    quality = D0.atl06_quality_summary.copy()
    if cplx_accept_threshold > 0:
        # in the 10-km bins where fewer than cplx_accept_threshold of the segments have a good quality summary,
        # the segments are tested with other quality criteria and a looser segment-difference tolerance
        bin_x, n_x = _value_codes(np.round(D0.x/1.e4))
        bin_y, n_y = _value_codes(np.round(D0.y/1.e4))
        xy_bin = bin_x*n_y + bin_y
        with np.errstate(divide='ignore', invalid='ignore'):
            frac_good = np.bincount(xy_bin, weights=(D0.atl06_quality_summary == 0))/np.bincount(xy_bin)
        cplx_data = (frac_good < cplx_accept_threshold)[xy_bin]
        if np.any(cplx_data):
            quality[cplx_data] = (D0.snr_significance[cplx_data] > 0.02) | \
                (D0.n_fit_photons[cplx_data]/D0.w_surface_window_final[cplx_data] < 5)
            valid[cplx_data] |= (short | (seg_diff < 2*seg_diff_tol))[cplx_data]
    z = D0.z
    z[valid == 0] = np.nan
    z[quality == 1] = np.nan

    if lagrangian_frame is not None:
        # use only the segments that will be in the fit's tile (they are
        # edited first, so the edits don't depend on the tile), and keep
        # their positions at the epoch (x_epoch, y_epoch), which the
        # blockmedian averages with the other fields
        if 'x' not in D0.fields:
            D0.get_xy(SRS_proj4)
        xy_epoch = lagrangian_frame.assign_epoch_xy(D0)
        z[~lagrangian_frame.select(D0.x, D0.y, D0.time, xy_epoch=xy_epoch)] = np.nan

    if N_target is not None and lagrangian_frame is not None:
        # the blockmedian gives one value for each blockmedian_scale of
        # along-track distance with data in each track (beam): count the
        # (20 m) segment positions with data
        L_tracks = 20.*np.sum(np.isfinite(z))
        blockmedian_scale = np.maximum(blockmedian_scale, L_tracks/N_target)
        print(f'\t read_ICESat-2: IS2 blockmedian scale = {np.round(blockmedian_scale)} (lagrangian, {L_tracks/1000:.0f} km of tracks in the tile)')

    # the fields returned (but those computed below), and the slopes for sigma_corr
    datasets = list(output_fields)
    if 'x_epoch' in D0.fields:
        datasets += ['x_epoch', 'y_epoch']
    computed = ['sensor', 'sigma_corr', 'sigma_corr_base']
    out_fields = list(dict.fromkeys([field for field in datasets if field not in computed] + ['dh_fit_dx', 'dh_fit_dy']))
    if blockmedian_scale is not None:
        # decimate along track: in each track, the mean of the segments with
        # the median z in each blockmedian_scale bin of x_atc.  Segments inside
        # the no-decimation mask (if any) are all kept, and are left out of
        # the blockmedian
        if no_decimation_mask is not None and 'x' not in D0.fields:
            D0.get_xy(SRS_proj4)
        xy_epoch = (D0.x_epoch, D0.y_epoch) if 'x_epoch' in D0.fields else None
        inside = in_no_decimation_mask(no_decimation_mask, D0.x, D0.y, D0.time,
                                       frame=lagrangian_frame, xy_epoch=xy_epoch) & np.isfinite(z)
        i0, i1 = track_blockmedian_index(D0.x_atc, np.where(inside, np.nan, z), track, blockmedian_scale)
        i_inside = np.flatnonzero(inside)
        out = {field: np.concatenate([_pair_nanmean(getattr(D0, field)[i0], getattr(D0, field)[i1]),
                                      getattr(D0, field)[i_inside]]) for field in out_fields}
        if 'x_epoch' in out:
            # values that average two segments: their positions at the
            # epoch are interpolated again, at the averaged position
            # (see decimation_mask.blockmedian)
            averaged = np.flatnonzero(i0 != i1)
            out['x_epoch'][averaged] = np.nan
            out['y_epoch'][averaged] = np.nan
        out_track = np.concatenate([track[i0], track[i_inside]])
        if i_inside.size > 0:
            # each track's blockmedian values (in bin order), then its segments inside the mask
            out_order = np.lexsort((np.r_[np.arange(i0.size), i_inside],
                                    np.r_[np.zeros(i0.size), np.ones(i_inside.size)], out_track))
            out = {field: val[out_order] for field, val in out.items()}
            out_track = out_track[out_order]
    else:
        out = {field: getattr(D0, field) for field in out_fields}
        out_track = track

    # sigma_corr, from the median slopes of each track
    if DEM_slope_bias_scale is None:
        # N.B.  1/29/26: changed sigma_geo_x from 8 to 3.5
        sigma_geo_x = 3.5
        dhdx_med = track_nanmedian(out['dh_fit_dx'], out_track, n_tracks)
        dhdy_med = track_nanmedian(out['dh_fit_dy'], out_track, n_tracks)
        sigma_corr = np.sqrt(0.03**2+sigma_geo_x**2*(dhdx_med**2+dhdy_med**2))
    else:
        sigma_corr = np.zeros(n_tracks) + 0.03
    sigma_corr[~np.isfinite(sigma_corr)] = 0.1

    keep = np.flatnonzero(np.isfinite(out['z']))
    if keep.size == 0:
        return []
    z_out = out['z'][keep]
    # sigma_corr_base: sigma_corr without the slope term (the vertical
    # expression of the geolocation error), for fits that estimate
    # horizontal offsets (slope biases) instead
    out.update({'sensor': np.zeros_like(out['x'][keep]) + sensor,
                'sigma_corr': np.zeros_like(z_out) + sigma_corr[out_track[keep]],
                'sigma_corr_base': np.zeros_like(z_out) + 0.03})
    dd = {field: out[field] if field in computed else out[field][keep] for field in datasets}
    return [D0.copy_attrs().from_dict(dd, fields=datasets)]


def main():
    import glob
    #gI_file='/Volumes/insar10/ben/IS2_tiles/GL/GeoIndex.h5'
    gI_file=glob.glob('/Volumes/ice2/ben/scf/GL_06/latest/tiles/*/GeoIndex.h5')[0]
    xy0=[-170000.0, -2280000.0]
    dI=pc.data().from_list(read_ICESat2(xy0, {'x':4.e4, 'y':4.e4}, gI_file, cplx_accept_threshold=0.25))
    import matplotlib.pyplot as plt

    plt.scatter(dI.x, dI.y, c=dI.z, linewidth=0); plt.colorbar()
    plt.axis('equal')


if __name__=='__main__':
    main()
