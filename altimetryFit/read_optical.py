#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 27 09:43:00 2022

@author: ben
"""

import numpy as np
#import matplotlib.pyplot as plt
from altimetryFit.read_ICESat2 import read_ICESat2
from LSsurf.matlab_to_year import matlab_to_year
from altimetryFit.read_DEM_data import read_DEM_data
from altimetryFit.decimation_mask import read_no_decimation_mask, blockmedian_outside_mask
# laser_key is defined in altimetryFit.sensors (imported here for older code)
from altimetryFit.sensors import laser_key, geolocation_error
import pointCollection as pc

import glob

def find_gI_files(gI_files):

    out_list=[]
    if not isinstance(gI_files, (list, tuple)):
        if isinstance(gI_files, dict):
            gI_files = list(gI_files.items())
        if isinstance(gI_files, str):
            gI_files=[gI_files]
    for file in gI_files:
        out_list += glob.glob(file)
    return out_list


def read_ICESat(xy0, W, gI_files, sensor=None, hemisphere=-1, DEM=None):
    #fields=[ 'IceSVar', 'deltaEllip', 'numPk', 'ocElv', 'reflctUC', 'satElevCorr',  'time',  'x', 'y', 'z']
    if sensor is None:
        sensor=laser_key()['ICESat1']
    fields=['x','y','z','time']
    D0=[]
    box=[xy0[0]+np.array([-W['x']/2, W['x']/2]), xy0[1]+np.array([-W['y']/2, W['y']/2])]
    for file in gI_files:
        temp = pc.geoIndex().from_file(file).query_xy_box(*box, fields=fields)
        if temp is not None:
            D0 += temp
    if D0 is None:
        return None
    for D in D0:
        if hemisphere==-1:
            # ICESat time is seconds after Noon, Jan 1 2000.
            # Convert to years after Midnight, Jan 1 2000
            # full calculation:
            #t_is1=np.datetime64('2000-01-01T12:00:00')\
            #    + D.time*np.timedelta64(1,'s')
            #D.time = 2000. + (t_is1 \
            #    - np.datetime64('2000-01-01T00:00:00')) \
            #    / np.timedelta64(1, 's') / (24*3600*365.25)
            #simplified version (checked that this gives the same results):
            D.time=2000+0.5/365.25+D.time/24./3600./365.25
        else:
            D.time=matlab_to_year(D.time)
        if DEM is not None:
            slope_mag=np.sqrt(DEM.interp(D.x, D.y, field='z_x')**2+
                              DEM.interp(D.x, D.y, field='z_y')**2)
        else:
            slope_mag=np.abs(np.diff(D.z)/(7000*np.diff(D.time*24*3600*365.25)))
        # note: changed sigma to 0.06 as a test, 1/20/2022
        # note: changed sigma to 0.25, sigma_corr to 0.2 to handle extrapolated errors, 8/15/2023.
        D.assign({'sigma':np.zeros_like(D.x) + 0.25, \
                  'sigma_corr':np.zeros_like(D.x) + 0.2,\
                  'sensor':np.zeros_like(D.x)+sensor, \
                  'slope_mag':slope_mag})
    return D0


def read_ATM_ICESSN(xy0, W, gI_files, sensor=None, track_identifier=None):
    if sensor is None:
        sensor=laser_key()['ATM_ICESSN']
    fields=['x','y','z','time','sigma', 'track_identifier','south_to_north_slope','west_to_east_slope']

    if isinstance(track_identifier, (int, float)):
        track_identifier=np.array(track_identifier)

    if W is not None:
        dx=1.e4
        bds={'x':np.r_[np.floor((xy0[0]-W['x']/2)/dx), np.ceil((xy0[0]+W['x']/2)/dx)]*dx, \
                     'y':np.r_[np.floor((xy0[1]-W['y']/2)/dx), np.ceil((xy0[1]+W['y']/2)/dx)]*dx}
        px, py=np.meshgrid(np.arange(bds['x'][0], bds['x'][1]+dx, dx),
                           np.arange(bds['y'][0], bds['y'][1]+dx, dx))
    else:
        px=np.array([xy0[0]])
        py=np.array([xy0[1]])

    D0=[]
    for file in gI_files:
        temp = pc.geoIndex().from_file(file).query_xy((px.ravel(), py.ravel()), fields=fields)
        if temp is not None:
            for Di in temp:
                Di.assign(sensor=np.zeros_like(Di.time)+sensor,
                          slope_mag = np.sqrt(Di.south_to_north_slope**2+Di.west_to_east_slope**2),
                          sigma_corr = 0.025 + np.zeros_like(Di.time))
                Di.sigma=np.sqrt(Di.sigma**2 + 0.05**2 + (4*Di.slope_mag)**2)
                if track_identifier is not None:
                    by_track_id = np.isin(Di.track_identifier, track_identifier)
                    # in some ICESSN there are no nadir points- in these cases,
                    # track 2 is the best option
                    if not np.any(by_track_id) and np.all(track_identifier==0):
                        by_track_id = np.isin(Di.track_identifier, np.array([2]))
                    Di.index(by_track_id)
            D0 += temp
    return D0

def read_ATM(xy0, W, gI_files, sensor=None, blockmedian_scale=100., slope_rescale=1., no_decimation_mask=None,
             lagrangian_frame=None):
    if sensor is None:
        sensor=laser_key()['ATM']
    fields=['x','y','z', 'time','bias_50m', 'noise_50m', 'N_50m','slope_x','slope_y']
    if W is not None:
        dx=1.e4
        bds={'x':np.r_[np.floor((xy0[0]-W['x']/2)/dx), np.ceil((xy0[0]+W['x']/2)/dx)]*dx, \
                     'y':np.r_[np.floor((xy0[1]-W['y']/2)/dx), np.ceil((xy0[1]+W['y']/2)/dx)]*dx}
        px, py=np.meshgrid(np.arange(bds['x'][0], bds['x'][1]+dx, dx),
                           np.arange(bds['y'][0], bds['y'][1]+dx, dx))
    else:
        px=np.array([xy0[0]])
        py=np.array([xy0[1]])

    D0=[]
    for file in gI_files:
        temp = pc.geoIndex().from_file(file).query_xy((px.ravel(), py.ravel()), fields=fields)
        if temp is not None:
            D0 += temp

    if D0 is None:
        return D0
    for ind, D in enumerate(D0):
        for field in D.fields:
            setattr(D, field, getattr(D, field).ravel())
        good=np.isfinite(D.bias_50m) & (D.N_50m > 20) & (np.abs(D.bias_50m) < 20)
        slope_mag=np.sqrt(D.slope_x**2 + D.slope_y**2)*slope_rescale
        D.assign({'slope_mag':slope_mag})
        good=good & (D.bias_50m < 0.5) & (slope_mag < 6*np.pi/180) & (np.abs(D.bias_50m) < 10)
        D.assign({'sigma': np.sqrt((4*slope_mag)**2+D.noise_50m**2+0.05**2),
                     'sigma_corr':0.025+np.zeros_like(D.time)})
        good = good & np.isfinite(D.sigma+D.sigma_corr)
        good=good.ravel()
        D.assign({'sensor':np.zeros_like(D.time)+sensor})
        D.time=matlab_to_year(D.time)
        D0[ind]=D.copy_subset(good, datasets=['x','y','z','time',
                                              'sigma','sigma_corr','sensor',
                                              'slope_mag'])
        if lagrangian_frame is not None:
            # use only the data that will be in the fit's tile (and keep
            # their positions at the epoch, x_epoch and y_epoch)
            lagrangian_frame.select_data(D0[ind])
        if blockmedian_scale is not None and D0[ind].size > 0:
            blockmedian_outside_mask(D0[ind], blockmedian_scale, no_decimation_mask,
                                     frame=lagrangian_frame)
    return D0

def read_LVIS(xy0, W, gI_files, sensor=None, blockmedian_scale=100, no_decimation_mask=None,
              lagrangian_frame=None):
    if sensor is None:
        sensor=laser_key()['LVIS']
    fields={'x','y','z','time','bias_50m', 'noise_50m','slope_x','slope_y'}
    D0=[]
    for gI_file in gI_files:
        temp = pc.geoIndex().from_file(gI_file).query_xy_box(xy0[0]+np.array([-W['x']/2, W['x']/2]), xy0[1]+np.array([-W['y']/2, W['y']/2]), fields=fields)
        if temp is not None:
            D0 += temp
    for ind, D in enumerate(D0):
        slope_mag=np.sqrt(D.slope_x**2 + D.slope_y**2)
        if 'bias_50m' in D.fields:
            # older LVIS data have the wrong sign on their 'bias' field
            D.bias_50m *=-1
            good = (D.bias_50m < 0.5) & (slope_mag < 6*np.pi/180) & (np.abs(D.bias_50m) < 10)
            sigma = np.sqrt((4 * slope_mag)**2 + D.noise_50m**2 + 0.05**2)
        else:
            # Newer LVIS data don't have a bias field, and have days_J2k for a time field
            good =  slope_mag < 6*np.pi/180
            sigma = np.sqrt((4*slope_mag)**2 + 0.05**2)
            D.assign( time = D.days_J2k / 365.25 + 2000 )
        good=good.ravel()
        if not np.any(good):
            continue
        D.assign({  'sigma': sigma,
                    'sigma_corr' : 0.025+np.zeros_like(D.time),
                    'slope_mag' : slope_mag})
        #if D.size==D.zb.size:
        #    # some LVIS data have a zb field, which is a better estimator of surface elevation than the 'z' field
        #    D.z=D.zb
        D.assign({'sensor':np.zeros_like(D.time)+sensor})
        D.time=matlab_to_year(D.time)
        D0[ind]=D.copy_subset(good, datasets=['x','y','z','time','sigma',
                                              'sigma_corr','sensor',
                                              'slope_mag'])
        if lagrangian_frame is not None:
            # use only the data that will be in the fit's tile (and keep
            # their positions at the epoch, x_epoch and y_epoch)
            lagrangian_frame.select_data(D0[ind])
        if D0[ind].size > 5:
            blockmedian_outside_mask(D0[ind], blockmedian_scale, no_decimation_mask,
                                     frame=lagrangian_frame)
    return D0


def read_optical_data(xy0, W, hemisphere=1, GI_files=None, \
              bm_scale=None, N_target=None,\
              target_area=None,\
              SRS_proj4=None,\
              mask_file=None, DEM_file=None, \
              geoid_file=None, water_mask_threshold=None,
              mask_floating=False,
              tide_mask_file=None,
              time_range=None,
              dem_subset_TF=False,
              seg_diff_tol=4,
              pgc_url_file=None,
              DEM_dt_min=None,
              DEM_t_buffer=None,
              DEM_slope_bias_scale=None,
              DEM_sigma_corr=20,
              data_sigma_max=None,
              problem_DEM_files=None,
              xy_bias_file=None,
              no_decimation_mask=None,
              lagrangian_frame=None,
              read_DEM_shift_estimates=False,
              DEM_block_screen=None,
              DEM_bias_models=None):
    """
    Read laser-altimetry and DEM data from geoIndex files.

    Parameters
    ----------
    xy0 : iterable or list of two numbers
        center of region to read.
    W : numeric
        Width of region to read.
    hemisphere : numeric, optional
        Hemisphere. The default is 1.
    GI_files : dict, optional
        dictionary giving the location of geoindex files for each data type. The default is None.
        ICESat-2 can instead come from an ATL06T GeoParquet database (altimetryData.atl06t):
        "ICESat2_ATL06T": {"root": ROOT, "version": "current" or a version or pin name,
        "exclude_incomplete": false}, or just its ROOT.  Give "ICESat2" or "ICESat2_ATL06T", not both.
    bm_scale : dict, optional
        dictionary giving the scale of the blockmedian to apply for laser and DEM data. The default is None.
    DEM_sigma_corr : float, optional
        tolerance on the constraint on the DEM bias.  The default is 20.
    N_target : dict, optional
        dictionary giving the maximum number of data from lasers and DEMs. The default is None.
    target_area : float, optional
        The expected area of the domain after data are selected. If None, will be calculated from W.  The default is None
    SRS_proj4 : str, optional
        projection specification. The default is None.
    mask_file : str, optional
        mask file to use in filtering data location. The default is None.
        DEM file to use in filtering data. The default is None.
    DEM_file : str, optional
        reference DEM against which DEM data will be tested based on DEM_tolerance
    DEM_dt_min : float, optional
        DEMs must be farther apart in time than this value, OTW the DEM with the largest errors will be edited out
    DEM_t_buffer : float, optional
        Do not use DEMs that are less than this time increment after/before the start/end of the time period
    geoid_file : str, optional
        geoid file to use in filtering data. The default is None.
    water_mask_threshold : float, optional
        data less than this elevation above the geoid are rejected. The default is None.
    mask_floating : str, optional
        mask file specifying floating data. The default is False.
    time_range : iterable of floats, optional
        time range within which are accepted.  The default is None
    dem_subset_TF : bool, optional
        If true, DEM data are subsetted to provide one value per year. The default is False.
    data_sigma_max : float, optional
        Data with sigma values larger than this value will be ignored
    problem_DEM_files: str, optional
        List of files containing DEM files to be excluded from the analysis
    xy_bias_file: str, optional
        file from which to read xy biases for ICESat-2 data.
    no_decimation_mask: str or pointCollection.grid.data, optional
        raster (or raster file) that is greater than 0.5 where data are not
        decimated.  The decimation scale for each data type is calculated from
        all of the data, as without a mask, but it is only applied outside the
        mask.  If the mask has a time dimension, it is evaluated at the data
        times. See altimetryFit.decimation_mask.  The default is None.
    lagrangian_frame: altimetryFit.lagrangian_functions.lagrangianFrame, optional
        In a full-lagrangian fit, the frame of the fit.  The data are read
        for xy0, W (the area that the tile's parcels cover during the fit),
        but the decimated sensors (ICESat-2, ATM, LVIS and DEMs) keep only
        the data that will be in the tile, their N_target values are counts
        of data in the tile, and the no-decimation mask is in lagrangian
        coordinates.  Their data have the positions at the epoch, in fields
        x_epoch and y_epoch (see lagrangianFrame.assign_epoch_xy), which
        update_data_for_lagrangian uses.  The default is None.
    read_DEM_shift_estimates: bool, optional
        If True, read each DEM's _shift_est.h5 registration file (if any),
        skip DEMs whose estimates fail the tests in
        read_DEM_data.apply_DEM_metadata, and apply the estimated shift and
        tilt to the others.  The default is False (DEMs are used as they are).
    DEM_block_screen: altimetryFit.DEM_block_stats.DEMBlockScreen, optional
        If given, the DEM data in blocks where the DEM's misfit to ICESat-2
        fails the screen's tests are removed (see read_DEM_data).
    DEM_bias_models: altimetryFit.DEM_bias_tables.DEMBiasModels, optional
        If given, each DEM's bias from fit_DEM_bias's models tables (plane +
        jitter + stripe) is subtracted from its data (see
        read_DEM_data.apply_DEM_bias_models).

    Returns
    -------
    D : pointCollection.data
         returned data.
    sensor_dict : dict
        Dictionary defining sensors associated with data 'sensor' values.
    DEM_meta_dict : dict
        Dictionary giving information about each DEM data file.

    """
    atc_shift_table=None
    laser_dict=laser_key()
    sensor_dict={num:name for name, num in laser_dict.items()}
    D=[]
    DEM=None
    if DEM_file is not None:
        DEM = pc.grid.data().from_geotif(DEM_file, \
                                       bounds=[ii+np.array([-1.1, 1.1])*W['x'] for ii in xy0])
        if 'z' in DEM.fields:
            DEM.calc_gradient()
    if bm_scale is None:
        bm_scale={'laser':100, 'DEM':200}
    if lagrangian_frame is None:
        no_decimation_mask = read_no_decimation_mask(no_decimation_mask, xy0, W)
    else:
        # the mask is in lagrangian coordinates: read it for the tile
        no_decimation_mask = read_no_decimation_mask(no_decimation_mask, lagrangian_frame.xy0,
                                                     lagrangian_frame.W)

    if 'ICESat2' in GI_files or 'ICESat2_ATL06T' in GI_files:

        D = read_ICESat2(xy0, W, find_gI_files(GI_files.get('ICESat2', [])),
                    archive=GI_files.get('ICESat2_ATL06T'),
                    SRS_proj4=SRS_proj4,
                    sensor=laser_dict['ICESat2'],
                    cplx_accept_threshold=0.25,
                    blockmedian_scale=bm_scale['laser'],
                    N_target=N_target['laser'],
                    seg_diff_tol=seg_diff_tol,
                    DEM_slope_bias_scale=DEM_slope_bias_scale,
                    t_range=time_range,
                    no_decimation_mask=no_decimation_mask,
                    lagrangian_frame=lagrangian_frame)

        for Di in D:
            if not hasattr(Di,'x'):
                continue
            Di.assign({'slope_mag':np.sqrt(DEM.interp(Di.x, Di.y, field='z_x')**2+
                                           DEM.interp(Di.x, Di.y, field='z_y')**2)})

            if xy_bias_file is not None:
                # imported here so that altimetryFit can be imported without ATL11
                from ATL11.calc_geoloc_bias import calc_geoloc_bias
                if hemisphere==1:
                    EPSG=3413
                else:
                    EPSG=3031
                atc_shift_table = calc_geoloc_bias(Di,
                                        atc_shift_csv_file=xy_bias_file,
                                        atc_shift_table=atc_shift_table,
                                        EPSG=EPSG, move_points=True)
                Di.z += Di.dh_geoloc
                if lagrangian_frame is not None and 'x_epoch' in Di.fields:
                    # the points moved: their positions at the epoch, too
                    lagrangian_frame.assign_epoch_xy(Di)
                # cleanup additional fields:
                for field in ['h_li','seg_azimuth','ref_azimuth','ref_coelv']:
                    Di.fields.remove(field)
            if data_sigma_max is not None:
                Di.index(Di.sigma < data_sigma_max)

    if 'ICESat1' in GI_files:
        D_IS = read_ICESat(xy0, W, find_gI_files(GI_files['ICESat1']),
                           sensor=laser_key()['ICESat1'],
                           hemisphere=hemisphere, DEM=DEM)
        if D_IS is not None:
            D += D_IS
    if 'LVIS' in GI_files:
        D_LVIS=read_LVIS(xy0, W,
                         find_gI_files(GI_files['LVIS']),
                         blockmedian_scale=bm_scale['laser'], sensor=laser_dict['LVIS'],
                         no_decimation_mask=no_decimation_mask,
                         lagrangian_frame=lagrangian_frame)
        if D_LVIS is not None:
            D += D_LVIS
    if 'ATM' in GI_files:
        D_ATM = read_ATM(xy0, W, find_gI_files(GI_files['ATM'])
                         , blockmedian_scale=bm_scale['laser'], sensor=laser_dict['ATM'],
                         no_decimation_mask=no_decimation_mask,
                         lagrangian_frame=lagrangian_frame)
        if D_ATM is not None:
            D += D_ATM
    if 'ATM_ICESSN' in GI_files:
        D_ATM = read_ATM_ICESSN(xy0, W, find_gI_files(GI_files['ATM_ICESSN']),
                                sensor=laser_dict['ATM_ICESSN'], track_identifier=0)
        if D_ATM is not None:
            D += D_ATM

    DEM_meta_dict=None
    if 'DEM' in GI_files:
        if hemisphere==1:
            year_offset=0
        else:
            year_offset=0.5
        DEM_time_range = time_range.copy()
        if time_range is not None and DEM_t_buffer is not None:
            DEM_time_range = np.array([DEM_time_range[0]+DEM_t_buffer, DEM_time_range[1]-DEM_t_buffer])
        D_DEM, sensor_dict, DEM_meta_dict = read_DEM_data(xy0, W, sensor_dict, \
                            gI_files=find_gI_files(GI_files['DEM']), \
                            hemisphere=hemisphere,
                            blockmedian_scale=bm_scale['DEM'],
                            time_range = DEM_time_range,
                            target_area=target_area,
                            N_target=N_target['DEM'],
                            DEM_dt_min=DEM_dt_min,
                            sigma_corr=DEM_sigma_corr,
                            pgc_url_file=pgc_url_file,
                            problem_DEM_files=problem_DEM_files,
                            subset_stack=dem_subset_TF,
                            data_sigma_max=data_sigma_max,
                            year_offset=year_offset,
                            no_decimation_mask=no_decimation_mask,
                            lagrangian_frame=lagrangian_frame,
                            read_shift_estimates=read_DEM_shift_estimates,
                            DEM_block_screen=DEM_block_screen,
                            DEM_bias_models=DEM_bias_models)
        if D_DEM is not None:
            D += D_DEM
    if len(D)==0:
        return None, None, None

    # if we have a geoid, delete data that are less than 10 m above it
    if geoid_file is not None:
        geoid=pc.grid.data().from_geotif(geoid_file, bounds=[xy0[0]+np.array([-1, 1])*W['x']*1.1, xy0[1]+np.array([-1, 1])*W['y']*1.1])
        for Di in D:
            if Di is not None:
                Di.assign({'geoid':geoid.interp(Di.x, Di.y)})
                if water_mask_threshold  is not None:
                    Di.index((Di.z-Di.geoid) > water_mask_threshold)

    if DEM_slope_bias_scale is not None and DEM_file is not None:
        # DEM should have been defined above and its gradient should have been
        # calculated
        for Di in D:
            Di.assign(z_x = DEM.interp(Di.x, Di.y, field='z_x'))
            Di.assign(z_y = DEM.interp(Di.x, Di.y, field='z_y'))
            # expected horizontal offsets: the geolocation error for each type
            # of sensor (see altimetryFit.sensors)
            E_geo = geolocation_error(Di.sensor, sensor_dict)
            for field in ['E_scale_z_x', 'E_scale_z_y']:
                Di.assign({field:E_geo.copy()})

    return D, sensor_dict, DEM_meta_dict
