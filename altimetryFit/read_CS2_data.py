#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 30 14:22:56 2019

@author: ben

Read CryoSat-2 POCA and swath elevations (CS2_proc output) for a fit.

Two sources are supported (keys of the index_files / GI_files dict):
    'POCA', 'swath': geoIndex files (or globs) of the CS2_proc tiles
    'CS2_archive': a CS2_proc GeoParquet archive (altimetryData format), given
        as {"root": ARCHIVE_ROOT, "region": "AA" or "Arctic"}, optionally with
        "sensors": a subset of ["CS2_POCA", "CS2_swath"] (default: both).

time is the decimal year in the convention of read_ICESat2 and read_DEM_data:
2000 + UTC calendar seconds since 2000-01-01 (leap seconds not counted) / (365.25
days).  It is computed from delta_time when the data have it; the time field of older
CS2_proc tiles (without delta_time) counts TAI seconds, and is converted.
"""

import datetime
import pointCollection as pc
import numpy as np
import json
import h5py
from importlib import resources
import os
import glob
from scipy.interpolate import RectBivariateSpline
# radar_key is defined in altimetryFit.sensors (imported here for older code)
from altimetryFit.sensors import radar_key

POCA_FIELDS = ['x', 'y', 'time', 'h', 'power', 'coherence']
SWATH_FIELDS = POCA_FIELDS + ['block_count', 'block_h_spread']
# CS2_proc fields read when present (older CS2_proc output does not have them)
OPTIONAL_FIELDS = ['abs_orbit', 'delta_time']

SECONDS_PER_YEAR = 24*3600*365.25
# TAI - UTC (s) from each UTC date on (CS2 data begin in 2010)
TAI_MINUS_UTC = (((1999, 1, 1), 32), ((2006, 1, 1), 33), ((2009, 1, 1), 34), ((2012, 7, 1), 35),
                 ((2015, 7, 1), 36), ((2017, 1, 1), 37))
# CS2 time_20_ku (TAI seconds since 2000-01-01T00:00:00 TAI) minus delta_time (GPS
# seconds since 2018-01-01T00:00:00 UTC); see CS2_proc.process_L1
TAI2000_MINUS_DELTA_TIME = 568080037.


def time_from_TAI2000(tai_seconds):
    '''
    decimal year (see the module docstring) from TAI seconds since
    2000-01-01T00:00:00 TAI (CS2 time_20_ku)
    '''
    tai_seconds = np.asarray(tai_seconds, dtype=float)
    # TAI seconds since 2000 at the start of each TAI_MINUS_UTC entry
    starts = np.array([(datetime.datetime(*date) - datetime.datetime(2000, 1, 1)).total_seconds() + dt
                       for date, dt in TAI_MINUS_UTC])
    dt = np.array([dt for _, dt in TAI_MINUS_UTC], dtype=float)
    ii = np.maximum(np.searchsorted(starts, tai_seconds, side='right') - 1, 0)
    return 2000. + (tai_seconds - dt[ii])/SECONDS_PER_YEAR


def time_from_delta_time(delta_time):
    '''
    decimal year (see the module docstring) from delta_time; after 2016 this is
    read_ICESat2's delta_time/(365.25 days) + 2018 + 0.5/365.25
    '''
    return time_from_TAI2000(np.asarray(delta_time, dtype=float) + TAI2000_MINUS_DELTA_TIME)


def set_time(D):
    '''
    set D.time from delta_time if D has it; otherwise D.time is the time of older
    CS2_proc output, 2000 + time_20_ku/(365.25 days), which is TAI - UTC (37 s since
    2017) later, and is converted
    '''
    if 'delta_time' in D.fields:
        D.time = time_from_delta_time(D.delta_time)
    else:
        D.time = time_from_TAI2000((np.asarray(D.time, dtype=float) - 2000.)*SECONDS_PER_YEAR)
    return D

# Archive sensors, their resolutions, and the reader keys they stand for
ARCHIVE_SENSORS = {'CS2_POCA': ('native', 'POCA'), 'CS2_swath': ('reduced', 'swath')}

# names of the power x slope correction tables in bias_lookup_dir, by hemisphere.
# Only Antarctic tables (CS_AA_*) have been made so far.
LOOKUP_TABLES = {
    -1: {'POCA': 'CS_AA_POCA_PS_correction.h5', 'swath': 'CS_AA_swath_PS_correction.h5'},
    1: {'POCA': 'CS_GL_POCA_PS_correction.h5', 'swath': 'CS_GL_swath_PS_correction.h5'},
}

# sigma_corr (m) for each kind of data; see compare_CS_IS2_POCA.ipynb.  The swath
# correlation analysis gives 0.25 m (a value of 0.5 m might edit fewer swath points;
# further testing is needed).
SIGMA_CORR = {'POCA': 0.13, 'swath': 0.25}


def lookup_table_files(bias_lookup_dir, hemisphere, POCA_file=None, swath_file=None):
    '''
    {'POCA': file, 'swath': file}: the correction tables for a hemisphere

    POCA_file and swath_file override the default names (LOOKUP_TABLES); relative
    names are taken relative to bias_lookup_dir.  A table that does not exist is an
    error, so that Antarctic tables are never used for Greenland by accident.
    '''
    if hemisphere not in LOOKUP_TABLES:
        raise ValueError(f'hemisphere must be 1 or -1 to choose the CS2 correction tables, not {hemisphere}')
    names = dict(LOOKUP_TABLES[hemisphere])
    if POCA_file is not None:
        names['POCA'] = POCA_file
    if swath_file is not None:
        names['swath'] = swath_file
    files = {key: os.path.join(bias_lookup_dir, name) for key, name in names.items()}
    for key, file in files.items():
        if not os.path.isfile(file):
            raise FileNotFoundError(f'no CS2 {key} correction table {file} for hemisphere {hemisphere}; give one '
                                    f'with the CS2 parameter file entry "{key}_correction_file"')
    return files


def known_bad_orbits():
    '''
    absolute orbits with known bad CS2 data (copied from CS2_fit/CS2_known_bad_orbits.json,
    CS2_fit commit 62f235a)
    '''
    bad_orbit_file = os.path.join(str(resources.files('altimetryFit')), 'package_data',
                                  'CS2_known_bad_orbits.json')
    with open(bad_orbit_file, 'r') as fh:
        return np.array(json.load(fh)[1], dtype=int)


def interp_sigma(D, DEM, bias_sigma_file):
    # read the grids from the file
    with h5py.File(bias_sigma_file,'r') as h5f:
        p_ctrs=np.array(h5f['log10_power'])
        log_s_ctrs=np.array(h5f['log10_slope'])
        bias_grid=np.array(h5f['bias_sm'])
        spread_grid=np.array(h5f['spread_sm'])

    # interpolate the slope from the DEM [must have a slope_mag field]
    DEM_slope_mag=DEM.interp(D.x, D.y, field='slope_mag')
    DEM_slope_mag[DEM_slope_mag < 10**(log_s_ctrs[1]+0.001)] = 10**(log_s_ctrs[1]+0.001)
    l_p=np.log10(D.power)

    # make the interpolators
    valid_grid=(np.isfinite(bias_grid) & np.isfinite(spread_grid))
    valid_interpolator = RectBivariateSpline(p_ctrs, log_s_ctrs,
                        valid_grid.astype(float),
                        kx=1, ky=1)
    temp=bias_grid.copy()
    temp[valid_grid==0]=0
    bias_interpolator=RectBivariateSpline(p_ctrs, log_s_ctrs,  temp, kx=1, ky=1)

    temp=spread_grid.copy()
    temp[valid_grid==0]=0
    spread_interpolator=RectBivariateSpline(p_ctrs, log_s_ctrs,  temp, kx=1, ky=1)
    # interpolate the biases
    D.assign({'sigma':spread_interpolator.ev(l_p, np.log10(DEM_slope_mag)),
            'bias_est':bias_interpolator.ev(l_p, np.log10(DEM_slope_mag))})
    # subtract the bias estimate from the surface height
    D.h -= D.bias_est
    D.index(valid_interpolator.ev(l_p, np.log10(DEM_slope_mag))==1)
    D.index(np.isfinite(D.h)& np.isfinite(D.sigma))


def _h5_has_field(filename, field):
    '''True if an indexed h5 file (field/bin or bin/field layout) has a field'''
    try:
        with h5py.File(filename, 'r') as h5f:
            if field in h5f:
                return True
            for key in h5f:
                if isinstance(h5f[key], h5py.Group) and len(h5f[key]) > 0:
                    return field in h5f[key]
    except OSError:
        pass
    return False


def query_geoIndex(xy0, W, index_files, fields):
    '''
    data from geoIndex files within the box of width W centered on xy0, or None

    The OPTIONAL_FIELDS are read if the first data file of an index has them
    (requesting a field that the files lack discards the data).  time is set by
    set_time.
    '''
    if isinstance(index_files, str):
        index_files=glob.glob(index_files)
    D=[]
    for index_file in index_files:
        GI = pc.geoIndex().from_file(index_file)
        try:
            Q = GI.query_xy_box(xy0[0]+W['x']*np.array([-1/2, 1/2]), xy0[1]+W['y']*np.array([-1/2, 1/2]),
                                get_data=False)
        except TypeError:
            continue
        if not Q:
            continue
        first_file = GI.resolve_path(next(iter(Q)))
        these_fields = fields + [f for f in OPTIONAL_FIELDS if _h5_has_field(first_file, f)]
        try:
            D += GI.get_data(Q, fields=these_fields)
        except TypeError:
            pass
    D = [set_time(Di) for Di in D if Di is not None]
    if len(D) == 0:
        return None
    # keep the optional fields only if every index had them
    keep = fields + [f for f in OPTIONAL_FIELDS if all(f in Di.fields for Di in D)]
    return pc.data(fields=keep).from_list(D)


def query_archive(xy0, W, archive, sensor, fields):
    '''
    data from a CS2_proc GeoParquet archive within the box of width W centered on xy0,
    or None.  time is the decimal year, from delta_time (time_from_delta_time).
    '''
    from altimetryData.read import read_box
    resolution, _ = ARCHIVE_SENSORS[sensor]
    columns = [f for f in fields if f not in ('x', 'y', 'time')] + OPTIONAL_FIELDS
    bds = [xy0[0]+W['x']*np.array([-1/2, 1/2]), xy0[1]+W['y']*np.array([-1/2, 1/2])]
    D = read_box(archive['root'], [sensor], resolution, archive['region'], bds=bds, columns=columns)
    if D is None or D.size == 0:
        return None
    D.assign(time=time_from_delta_time(D.delta_time))
    return D


def read_points(xy0, W, kind, index_files=None, archive=None):
    '''POCA or swath data from geoIndex files and/or an archive, or None'''
    fields = POCA_FIELDS if kind == 'POCA' else SWATH_FIELDS
    D = []
    if index_files is not None:
        D.append(query_geoIndex(xy0, W, index_files, fields))
    if archive is not None:
        for sensor in archive.get('sensors', list(ARCHIVE_SENSORS)):
            if ARCHIVE_SENSORS[sensor][1] == kind:
                D.append(query_archive(xy0, W, archive, sensor, fields))
    D = [Di for Di in D if Di is not None and Di.size > 0]
    if len(D) == 0:
        return None
    if len(D) == 1:
        return D[0]
    keep = fields + [f for f in OPTIONAL_FIELDS if all(f in Di.fields for Di in D)]
    return pc.data(fields=keep).from_list(D)


def read_swath_data(xy0, W, index_files=None, apply_filters=True, DEM=None,
                    bias_lookup_file=None, archive=None):
    D = read_points(xy0, W, 'swath', index_files=index_files, archive=archive)
    if D is None or D.size==0:
        return D

    D.index(D.power>0.)

    D.assign({'swath':np.ones_like(D.x, dtype=bool)})
    if bias_lookup_file is not None and DEM is not None:
        interp_sigma(D, DEM, bias_lookup_file)
    else:
        D.assign({'sigma':np.minimum(5, np.maximum(1, 0.95 -.4816*(np.log10(D.power)+14.3) +\
                                       1.12*np.sqrt(D.block_h_spread)))})
    D.assign({'sigma_corr':np.zeros_like(D.x)+SIGMA_CORR['swath']})

    if apply_filters:
        if np.any(D.block_count>1):
            D.index( (D.power > 1e-17) & (D.power < 1e-13) & \
                    (D.block_count > 3) & (D.block_h_spread < 15))
        else:
            D.index( (D.power > 1e-17) & (D.power < 1e-13) )
    return D

def read_poca_data(xy0, W, index_files=None, apply_filters=True, DEM=None, baseline_num=None,
                   bias_lookup_file=None, archive=None):
    D = read_points(xy0, W, 'POCA', index_files=index_files, archive=archive)
    if D is None or D.size==0:
        return D

    D.index(D.power>0.)

    if DEM is not None:
        if bias_lookup_file is not None:
            interp_sigma(D, DEM, bias_lookup_file)
        else:
            DEM_slope_mag=DEM.interp(D.x, D.y, field='slope_mag')
            D.assign({'sigma':np.maximum(0.5, 50*DEM_slope_mag + np.maximum(0, -0.64*(np.log10(D.power)+14)))})
    else:
        # if no DEM is specified, use a typical value of 0.01 for the slope
        D.assign({'sigma':50*0.01+ np.maximum(0, -0.64*(np.log10(D.power)+14))})

    if apply_filters:
        D.index((D.power > 5e-17)  & (D.power < 5e-13))

    # see compare_CS_IS2_POCA.ipynb
    D.assign({'sigma_corr':SIGMA_CORR['POCA']+np.zeros_like(D.x),
              'swath':np.zeros_like(D.x, dtype='bool')})
    return D

def read_CS2_data(xy0, W, index_files, apply_filters=True, DEM_file=None,
                  dem_tol=None, bias_lookup_dir=None, sensor_dict=None,
                  POCA_sensor=0, hemisphere=-1, POCA_correction_file=None,
                  swath_correction_file=None):
    '''
    CS2 POCA and swath data in a box of width W centered on xy0

    index_files: dict with keys 'POCA' and/or 'swath' (geoIndex files or globs)
        and/or 'CS2_archive' (see the module docstring).
    bias_lookup_dir: directory of power x slope correction tables (see
        lookup_table_files), used if DEM_file is given.  The tables are chosen by
        hemisphere, or given by POCA_correction_file and swath_correction_file.
    With apply_filters, the data of known bad orbits are removed (when the data
        have abs_orbit; older CS2_proc output does not).

    Returns a list of pointCollection.data objects
    '''
    if isinstance(W, (int, float)):
        W={'x':W,'y':W}

    if DEM_file is not None:
        DEM=pc.grid.data().from_geotif(DEM_file, bounds=[xy0[0]+np.array([-W['x']/2-1.e4, W['x']/2+1.e4]), \
                                    xy0[1]+np.array([-W['y']/2-1.e4, W['y']/2+1.e4])])
        gx, gy = np.gradient(DEM.z, DEM.y, DEM.x)
        DEM.assign({'slope_mag':np.abs(gx+1j*gy)})
    else:
        DEM=None

    lookup = {'POCA': None, 'swath': None}
    if bias_lookup_dir is not None and DEM is not None:
        lookup = lookup_table_files(bias_lookup_dir, hemisphere, POCA_file=POCA_correction_file,
                                    swath_file=swath_correction_file)

    archive = index_files.get('CS2_archive')
    D=[]
    if 'POCA' in index_files or archive is not None:
        D += [read_poca_data( xy0, W, index_files.get('POCA'), apply_filters=apply_filters, DEM=DEM,
                             bias_lookup_file=lookup['POCA'], archive=archive)]
    if 'swath' in index_files or archive is not None:
        D += [read_swath_data(xy0, W, index_files.get('swath'), apply_filters=apply_filters, DEM=DEM,
                              bias_lookup_file=lookup['swath'], archive=archive)]
    # eliminate Nonetype and empty objects within D
    D = [Di for Di in D if Di is not None and Di.size > 0]

    if DEM_file is not None:
        for Di in D:
            Di.assign(DEM=DEM.interp(Di.x, Di.y))
        if dem_tol is not None:
            for Di in D:
                dh_DEM = Di.h-Di.DEM
                Di.index(np.abs(dh_DEM-np.nanmedian(dh_DEM)) < dem_tol)

    if apply_filters:
        bad_orbits = known_bad_orbits()
        for Di in D:
            if 'abs_orbit' in Di.fields:
                Di.index(~np.isin(Di.abs_orbit.astype(int), bad_orbits))
            else:
                print("\t\tCS2 data have no abs_orbit field (older CS2_proc output): known bad orbits not removed")

    if sensor_dict is None or len(sensor_dict)==0:
        sensor_dict=radar_key()
    for Di in D:
        Di.assign(sensor=sensor_dict['CS2_POCA']+Di.swath, z=Di.h)

    return D
