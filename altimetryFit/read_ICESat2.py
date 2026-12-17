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

# fields read from an ATL06T database (altimetryData.atl06t): those of the tile reader, less latitude and
# longitude, which ATL06T does not store (x and y come from its geometry)
ATL06T_FIELDS = ['delta_time', 'h_li', 'h_li_sigma', 'atl06_quality_summary', 'segment_id', 'sigma_geo_h',
                 'dh_fit_dx', 'dh_fit_dy', 'n_fit_photons', 'w_surface_window_final', 'snr_significance',
                 'tide_ocean', 'x_atc', 'seg_azimuth', 'ref_azimuth', 'ref_coelv', 'rgt', 'cycle_number',
                 'valid', 'BP', 'LR', 'spot']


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


def read_ATL06T(xy0, W, archive, t_range=None, threads=4, footprint=None):
    """
    ATL06 segments within the box of width W centered on xy0 (and within t_range, decimal years, if given) from an
    ATL06T GeoParquet database (altimetryData.atl06t), as a pointCollection.data with x, y, and ATL06T_FIELDS,
    like the tile reader: every field float64, NaN where ATL06T holds an integer fill value.  With a footprint
    (see read_ICESat2), only the S2 level-12 cells that meet it, and their neighbours, are read.  Returns
    (data or None, version name)
    """
    from altimetryData import atl06t
    src = ATL06T_source(archive)
    bbox = (xy0[0]-W['x']/2, xy0[1]-W['y']/2, xy0[0]+W['x']/2, xy0[1]+W['y']/2)
    cells = None
    if footprint is not None:
        epsg = int(atl06t.read_version(src['root'], src['version'])['crs'].split(':')[1])
        cells = atl06t.cells_for_points(*footprint_points(footprint), epsg)
    D, info = atl06t.read_box(src['root'], bbox=bbox, time_range=t_range, columns=ATL06T_FIELDS,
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


def read_ICESat2(xy0, W, gI_files, sensor=None, SRS_proj4=None, tiled=True, \
                 remove_overlap=False,
                 apply_hold_list=False,
                 seg_diff_tol=2, blockmedian_scale=None, cplx_accept_threshold=0.,
                 DEM_slope_bias_scale=None,
                 t_range=None, target_area=None, N_target=None,
                 no_decimation_mask=None, lagrangian_frame=None, archive=None, footprint=None):
    '''
    Read ICESat-2 ATL06 data for a region, edit them, and decimate them along track

    The data come from gI_files (pointCollection geoIndex files or tilingSchema json files of ATL06 tiles) or
    from an ATL06T GeoParquet database (altimetryData.atl06t): archive, given as its root directory or as
    {"root": ROOT, "version": "current" or a version or pin name, "exclude_incomplete": false}.  An entry of
    gI_files that is an ATL06T root directory is read as a database too.  Tiles and a database are not combined
    (they hold the same segments).

    footprint (a pointCollection.grid.data, optional) limits the read to the box's cells with finite, nonzero z
    (e.g. where a DEM has data, with a margin for the along-track editing): the tile reader reads only the
    10-km bins that meet the footprint, the database only the S2 level-12 cells that do (and their neighbours),
    and only the data in the footprint are kept, at their measured positions.

    With N_target, the blockmedian scale is increased from blockmedian_scale
    so that about N_target values are returned.  With a lagrangian_frame (in
    a full-lagrangian fit; see altimetryFit.lagrangian_functions.lagrangianFrame),
    only the segments that will be in the fit's tile are used, the scale is
    set from the along-track length of their pairs (the blockmedian pools the
    two beams of a pair), so that about N_target values are in the tile, and
    the no-decimation mask is evaluated in lagrangian coordinates.
    The sensor number defaults to that of ICESat2 in altimetryFit.sensors.
    '''
    if sensor is None:
        sensor=laser_key()['ICESat2']
    field_dict={None:['delta_time','h_li','h_li_sigma','latitude','longitude','atl06_quality_summary','segment_id','sigma_geo_h'],
                'fit_statistics':['dh_fit_dx', 'dh_fit_dy', 'n_fit_photons','w_surface_window_final','snr_significance'],
                'geophysical':['tide_ocean'],
                'ground_track':['x_atc','seg_azimuth', 'ref_azimuth','ref_coelv'],
                'orbit_info':['rgt','cycle_number'],
                'derived':['valid', 'BP','LR','spot']}
    if tiled:
        fields=[]
        for key in field_dict:
            fields += field_dict[key]
        fields += ['x','y']
    else:
        fields=field_dict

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
        D_arch, version = read_ATL06T(xy0, W, this_archive, t_range=t_read, footprint=footprint)
        if D_arch is not None:
            D0 += [D_arch]
        print(f"\t read_ICESat-2: ATL06T {ATL06T_source(this_archive)['root']} version {version}: "
              f"{0 if D_arch is None else D_arch.size} segments")

    for gI_file in gI_files:
        try:
            if gI_file.endswith('.h5'):
                D0 += pc.geoIndex().from_file(gI_file).query_xy((px.ravel(), py.ravel()), fields=fields)
            elif gI_file.endswith('.json'):
                tile_files = pc.tilingSchema().from_file(gI_file).filenames_for_box([bds['x'],bds['y']])
                for tile_file in tile_files:
                    #try:
                    if True:
                        D0 += [pc.indexedH5.data()\
                               .from_h5(tile_file)\
                                   .read([px.ravel(), py.ravel()], fields=fields)]
                    #except Exception:
                    #    pass
        except TypeError:
            print(f"read_ICESat-2: no data from {gI_file}")

    D0=pc.data().from_list(D0)
    if D0 is None or D0.size==0:
        return [None]

    # rename the h_li field to 'z', and set time to the year
    # note that the extra half day is needed because 2018 is in between two leap years
    # this means that time is years after Y2K + 2000
    D0.assign({'z': D0.h_li,
               'time':D0.delta_time/24/3600/365.25+2018.+0.5/365.25,
              'sigma':D0.h_li_sigma,
              'cycle':D0.cycle_number})

    if t_range is not None:
        D0.index((D0.time >= t_range[0]) & (D0.time <= t_range[1]))

    # remove points outside the requested region
    D0.index((D0.x>xy0[0]-W['x']/2) & (D0.x<xy0[0]+W['x']/2) &
             (D0.y>xy0[1]-W['y']/2) & (D0.y<xy0[1]+W['y']/2))
    if footprint is not None:
        D0.index(in_footprint(footprint, D0.x, D0.y))


    if remove_overlap:
        D0.index(np.mod(D0.segment_id, 2)==0)

    if D0 is None or D0.size==0:
        return [None]

    if N_target is not None and lagrangian_frame is None:
        # approximate expected count based on blockmedian scale:
        N_tracks=pc.unique_by_rows(np.c_[D0.rgt, D0.cycle_number, D0.BP, D0.LR]).shape[0]
        L_track = N_tracks*W['x']
        blockmedian_scale = np.maximum(blockmedian_scale, L_track/N_target)
        print(f'\t read_ICESat-2: IS2 blockmedian scale = {np.round(blockmedian_scale)}')

    if tiled:
        D0=pc.reconstruct_ATL06_tracks(D0)
    if apply_hold_list:
        hold_list = read_hold_files()
        hold_list = {(item[0], item[1]) for item in hold_list}
        D1=list()
        for ind, D in enumerate(D0):
            if D.size<2:
                continue
            delete_file = (D.cycle_number[0], D.rgt[0]) in hold_list
            if delete_file==0:
                D1.append(D)
    else:
        D1=D0

    # D1 is now a filtered version of D0
    if cplx_accept_threshold > 0:
        D_pt=pc.data().from_list(D1)
        bin_xy=1.e4*np.round((D_pt.x+1j*D_pt.y)/1.e4)
        cplx_bins=[]
        for xy0 in np.unique(bin_xy):
            ii=np.flatnonzero(bin_xy==xy0)
            if np.mean(D_pt.atl06_quality_summary[ii]==0) < cplx_accept_threshold:
                cplx_bins+=[xy0]
        cplx_bins=np.array(cplx_bins)
    else:
        cplx_bins=np.array(False)

    sigma_corr=np.zeros(len(D1))
    for ind, D in enumerate(D1):
        valid=segDifferenceFilter(D, setValid=False, toNaN=False, tol=seg_diff_tol)

        D.assign({'quality':D.atl06_quality_summary})

        cplx_data=np.isin(1.e4*np.round((D.x+1j*D.y)/1.e4), cplx_bins)
        if np.any(cplx_data):
            D.quality[cplx_data] = (D.snr_significance[cplx_data] > 0.02) | \
                (D.n_fit_photons[cplx_data]/D.w_surface_window_final[cplx_data] < 5)
            valid[cplx_data] |= segDifferenceFilter(D, setValid=False, toNaN=False, tol=2*seg_diff_tol)[cplx_data]

        D.z[valid==0] = np.nan
        D.z[D.quality==1] = np.nan
        if lagrangian_frame is not None:
            # use only the segments that will be in the fit's tile (they are
            # edited first, so the edits don't depend on the tile), and keep
            # their positions at the epoch (x_epoch, y_epoch), which the
            # blockmedian averages with the other fields
            if 'x' not in D.fields:
                D.get_xy(SRS_proj4)
            xy_epoch = lagrangian_frame.assign_epoch_xy(D)
            D.z[~lagrangian_frame.select(D.x, D.y, D.time, xy_epoch=xy_epoch)] = np.nan

    if N_target is not None and lagrangian_frame is not None:
        # the blockmedian pools the two beams of each pair along track, so a
        # pair gives one value for each blockmedian_scale of along-track
        # distance with data: count the (20 m) segment positions with data
        # in either beam
        L_pairs = 20.*np.sum([np.sum(np.any(np.isfinite(D.z).reshape(D.z.shape[0], -1), axis=1))
                              for D in D1 if 'z' in D.fields and D.z.size > 0])
        blockmedian_scale = np.maximum(blockmedian_scale, L_pairs/N_target)
        print(f'\t read_ICESat-2: IS2 blockmedian scale = {np.round(blockmedian_scale)} (lagrangian, {L_pairs/1000:.0f} km of pairs in the tile)')

    for ind, D in enumerate(D1):
        #D.index(np.isfinite(D.z))
        if blockmedian_scale is not None:
            if blockmedian_scale is not None:
                # segments inside the no-decimation mask (if any) are all kept,
                # and are left out of the blockmedian
                if no_decimation_mask is not None and 'x' not in D.fields:
                    D.get_xy(SRS_proj4)
                xy_epoch = (D.x_epoch, D.y_epoch) if 'x_epoch' in D.fields else None
                inside = in_no_decimation_mask(no_decimation_mask, D.x, D.y, D.time,
                                               frame=lagrangian_frame, xy_epoch=xy_epoch) & np.isfinite(D.z)
                z_bm = D.z.copy()
                z_bm[inside] = np.nan
                # blockmedian by the mean of strong and weak beams
                bm_ind = pc.pt_blockmedian(D.x_atc, np.zeros_like(D.z),
                                        z_bm, blockmedian_scale, return_index=True)[3]
                i_inside = np.flatnonzero(inside.ravel())
                if len(bm_ind)==0 and len(i_inside)==0:
                    continue
                for field in D.fields:
                    temp=getattr(D, field).ravel()
                    if len(bm_ind) > 0:
                        bm_vals=np.nanmean(np.concatenate([temp[bm_ind[:,0],None], temp[bm_ind[:,1],None]], axis=1), axis=1)
                    else:
                        bm_vals=np.zeros(0, dtype=temp.dtype)
                    setattr(D, field, np.concatenate([bm_vals, temp[i_inside]]))
                if 'x_epoch' in D.fields and len(bm_ind) > 0:
                    # values that average two segments: their positions at the
                    # epoch are interpolated again, at the averaged position
                    # (see decimation_mask.blockmedian)
                    averaged = np.flatnonzero(bm_ind[:, 0] != bm_ind[:, 1])
                    D.x_epoch[averaged] = np.nan
                    D.y_epoch[averaged] = np.nan

        if 'x' not in D.fields:
            D.get_xy(SRS_proj4)

        D.assign({'sensor':np.zeros_like(D.x)+sensor})
        if np.any(np.isfinite(D.dh_fit_dy)):
            dhdy_med=np.nanmedian(D.dh_fit_dy)
            dhdx_med=np.nanmedian(D.dh_fit_dx)
        else:
            dhdy_med=np.nan
            dhdx_med=np.nan
        if DEM_slope_bias_scale is None:
            # N.B.  1/29/26: changed sigma_geo_x from 8 to 3.5
            sigma_geo_x = 3.5
            sigma_corr[ind]=np.sqrt(0.03**2+sigma_geo_x**2*(dhdx_med**2+dhdy_med**2))
        else:
            sigma_corr[ind]=0.03
        if ~np.isfinite(sigma_corr[ind]):
            sigma_corr[ind]=0.1
        # sigma_corr_base: sigma_corr without the slope term (the vertical
        # expression of the geolocation error), for fits that estimate
        # horizontal offsets (slope biases) instead
        D.assign({'sigma_corr':np.zeros_like(D.z)+sigma_corr[ind],
                  'sigma_corr_base':np.zeros_like(D.z)+0.03})
        datasets=['x','y','z','time', 'delta_time',
                  'sigma','sigma_corr','sigma_corr_base','rgt','cycle',
                  'spot', 'sensor', 'BP','LR',
                  'ref_coelv','ref_azimuth','seg_azimuth','h_li']
        if 'x_epoch' in D.fields:
            datasets += ['x_epoch', 'y_epoch']
        D1[ind]=D.copy_subset(np.flatnonzero(np.isfinite(D.z)), datasets=datasets)

    return [Di for Di in D1 if 'z' in Di.fields and np.any(np.isfinite(Di.z))]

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
