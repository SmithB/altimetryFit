#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 25 17:53:26 2023

@author: ben
"""
import numpy as np
import pointCollection as pc
import os
import json
import glob
import h5py
import re
import datetime
import altimetryFit as aF
from .get_ATC_xform import get_DEM_ATC_xform
from LSsurf.subset_DEM_stack import subset_DEM_stack
from .remove_overlapping_DEM_data import remove_overlapping_DEM_data
from .decimation_mask import blockmedian_outside_mask
from .sensors import first_DEM_sensor_number, sensor_from_attr_name


def get_2m_filename(thefile):
    DEM_re=re.compile(r'(.*)_\d+m_(.*)')
    return '_2m_'.join(DEM_re.search(os.path.basename(thefile)).groups()).replace('_filt.tif','.tif')

def decimal_year(this_datetime):
    '''decimal year for a datetime, as in pointCollection.grid.DEM_year'''
    delta = this_datetime - datetime.datetime(2000, 1, 1, 0, 0, 0)
    return 2000 + 1/365.25*(delta.days + delta.seconds/24./3600.)

def time_from_DEM_meta(meta):
    '''
    Acquisition time (decimal year) from the PGC (STAC) metadata of a strip DEM

    The time is properties/datetime, the time of the first image of the pair
    (as in pointCollection.grid.DEM_year).  Returns None if it is not there.
    '''
    try:
        thestr = meta['properties']['datetime']
    except (KeyError, TypeError):
        return None
    return decimal_year(datetime.datetime.strptime(thestr, '%Y-%m-%dT%H:%M:%SZ'))

def sibling_segment_meta(filename):
    '''
    The PGC metadata of another segment of the same strip DEM, if one is saved

    The segments of a strip share its pair of images, so their acquisition
    times are the same.  Metadata are looked for where get_pgc saves them
    (the meta directory next to the DEM's directory) and in the DEM's
    directory and its meta subdirectory.
    '''
    # e.g. SETSM_s2s041_WV01_20200212_{id1}_{id2}_32m_lsf_seg1_dem_filt.tif,
    # or (newer) ..._32m_seg1_dem_filt.tif
    DEM_re = re.compile(r'(SETSM_.*?)_\d+m_(?:.*_)?seg\d+')
    m = DEM_re.search(os.path.basename(filename))
    if m is None:
        return None
    # PGC metadata files are named {pair}_{res}_..._seg{N}.json (not, e.g.,
    # the _shift_est.json files next to the DEMs)
    meta_re = re.compile(re.escape(m.group(1)) + r'_\d+m_(?:.*_)?seg\d+\.json$')
    thedir = os.path.dirname(filename)
    for meta_dir in [os.path.join(os.path.dirname(thedir), 'meta'), os.path.join(thedir, 'meta'), thedir]:
        for meta_file in sorted(glob.glob(os.path.join(meta_dir, m.group(1)+'_*seg*.json'))):
            if meta_re.search(os.path.basename(meta_file)) is None:
                continue
            try:
                with open(meta_file) as fh:
                    meta = json.load(fh)
            except Exception:
                continue
            if time_from_DEM_meta(meta) is not None:
                return meta
    return None

def DEM_acquisition_time(filename, pgc_url_file=None, VERBOSE=False):
    '''
    Full acquisition time (decimal year) of a strip DEM, and its PGC metadata

    The time is read from the DEM's PGC metadata (see get_pgc, which downloads
    the metadata if they are not saved and pgc_url_file has a url for the
    DEM), or, failing that, from the saved metadata of another segment of the
    same strip.  If neither is found, the time is pointCollection.grid.DEM_year,
    which falls back to midnight of the date in the filename.

    Returns
    -------
    time : float
    meta : dict or None
        the DEM's own metadata, if they were read
    source : str
        'meta', 'segment_meta', or 'filename'
    '''
    meta = None
    try:
        meta = aF.get_pgc(filename, pgc_url_file, targets=['meta'])['meta']
    except Exception as e:
        if VERBOSE:
            print(f"read_DEM_data: no PGC metadata for {os.path.basename(filename)} ({e})")
    t = time_from_DEM_meta(meta)
    if t is not None:
        return t, meta, 'meta'
    t = time_from_DEM_meta(sibling_segment_meta(filename))
    if t is not None:
        return t, meta, 'segment_meta'
    return pc.grid.DEM_year(filename), meta, 'filename'

def read_problem_DEM_file(GI_files, problem_DEM_files=None):
    # some DEMs come up as problematic in testing.  Here is where we remove them
    # need to make a 'problem_DEMs.txt' file in the same directory as the GI.
    # Optionally, we can read a problem_DEM file listing problematic DEMs found
    # from different sources
    # Lines should have a filename (directory not required) and an optional comment
    DEM_list=[]
    if problem_DEM_files is None:
        problem_DEM_files = []
    for ff in GI_files:
        problem_DEM_files += glob.glob(
            os.path.join(os.path.dirname(ff),'problem_DEMs*.txt'))

    for file in problem_DEM_files:
        with open(file,'r') as fh:
            for line in fh:
                # skip commented lines
                if line[0] == '#':
                    continue
                DEM_list += [line.split('#')[0].rstrip()]
    problem_DEMs=[]
    for thefile in DEM_list:
        try:
            thefile=get_2m_filename(thefile)
        except Exception:
            continue
        if thefile not in problem_DEMs:
            problem_DEMs += [thefile]
    return problem_DEMs

def apply_DEM_metadata(D, DEM_meta_config):
    DEM_meta_config_default = {
        'max_offset':20,
        'min_f_valid':10,
        'sigma_percentile_max':99,
        'sigma_max':3,
        'sigma_percentile_for_fit':97.5,
        'sigma_improvement_for_shift':0.25,
        'sigma_f_improvement_for_shift':0.25
        }
    if isinstance(DEM_meta_config, str) and os.path.isfile(DEM_meta_config):
        # assume DEM_meta_config is a file
        with open(DEM_meta_config,'r') as fh:
            DEM_meta_config = json.loads(fh.read())
    if DEM_meta_config is None:
        DEM_meta_config={}
    for key, val in DEM_meta_config_default.items():
        if key not in DEM_meta_config:
            DEM_meta_config[key]=val

    for rep_str in ['_dem_filt.tif','.tif']:
        if rep_str in D.filename:
            break
    meta_file = D.filename.replace(rep_str,'_shift_est.h5')
    if not os.path.isfile(meta_file):
        return {'skip':False,'calc_fine_fit':True}, DEM_meta_config

    meta={}
    try:
        with h5py.File(meta_file,'r') as h5f:
            for key in h5f['meta'].keys():
                meta[key]=np.array(h5f['meta'][key])
        if ( (not np.isfinite(meta['sigma']))
            or meta['sigma'] > DEM_meta_config['sigma_max']
            or (meta['delta_x']**2 + meta['delta_y']**2) > DEM_meta_config['max_offset']**2
            or (('sigma_percentile' in meta) and (meta['sigma_percentile'] > DEM_meta_config['sigma_percentile_max']))
           ):
            return {'skip':True}, DEM_meta_config
        #if meta['sigma_percentile'] > DEM_meta_config['sigma_percentile_for_fit']:
        #    meta['calc_bias_grid']=True
        #else:
        #    meta['calc_bias_grid']=False
    except Exception as e:
        print(f"read_DEM_data:apply_DEM_metadata: reading {meta_file}, encountered error:")
        print(e)
        print('----')
    meta['calc_grid_bias']=True
    delta_var = meta['sigma_unshifted']**2-meta['sigma']**2
    if  delta_var > DEM_meta_config['sigma_improvement_for_shift']**2 and\
        delta_var/meta['sigma']**2 >  DEM_meta_config['sigma_f_improvement_for_shift']**2:
        D.x += meta['delta_x']
        D.y += meta['delta_y']
        meta['shift_applied']=True
    else:
        meta['shift_applied']=False
    dx=D.x-meta['x']
    dy=D.y-meta['y']
    D.z -= dx*meta['dh_dx'] + dy*meta['dh_dy']
    meta['tilt_applied']=True
    return meta, DEM_meta_config

def apply_DEM_bias_models(D, DEM_bias_models, VERBOSE=False):
    '''
    Subtract each DEM's bias from fit_DEM_bias's models tables from its data, in place.

    D: DEM data objects (with a filename attribute); DEM_bias_models: an
    altimetryFit.DEM_bias_tables.DEMBiasModels.  The bias is the plane +
    jitter + stripe of the DEM's strip (DEM - surface: see
    DEM_bias_tables.SIGN_CONVENTION), so the corrected elevation is z -
    bias; the fit's dh/dt is not used.  Each object gets a DEM_bias_corr
    field (the bias subtracted: 0 for a DEM without a model, which is left
    as it is).  Returns the number of DEMs corrected and the files of those
    without a model (DEMs with no data are not counted).
    '''
    n_corrected, no_model = 0, []
    for Di in D:
        if Di.size == 0:
            Di.assign(DEM_bias_corr=np.zeros(0))
            continue
        bias = DEM_bias_models.bias(Di.filename, Di.x, Di.y)
        has_model = np.isfinite(bias)
        corr = np.where(has_model, bias, 0.)
        Di.z = Di.z - corr
        Di.assign(DEM_bias_corr=corr)
        if np.any(has_model):
            n_corrected += 1
        else:
            no_model.append(Di.filename)
    if VERBOSE:
        print(f"\tread_DEM_data: subtracted the fit_DEM_bias bias from {n_corrected} DEMs; "
              f"{len(no_model)} DEMs have no model and are not corrected")
    return n_corrected, no_model


def read_DEM_data(xy0, W, sensor_dict, gI_files=None, hemisphere=1, sigma_corr=20.,
                  blockmedian_scale=100., N_target=None, subset_stack=False, year_offset=0.5,
                  DEM_dt_min=None,
                  read_basis_vectors=True,
                  pgc_url_file=None,
                  DEM_meta_config=None, DEM_res=32,
                  problem_DEM_files=None,
                  DEBUG=False,
                  target_area=None,
                  time_range=None,
                  data_sigma_max=None,
                  include_xtrack=False, VERBOSE=True,
                  no_decimation_mask=None,
                  lagrangian_frame=None,
                  read_shift_estimates=False,
                  DEM_block_screen=None,
                  DEM_bias_models=None):
    '''
    Read DEM data for a region, and decimate them

    With N_target, the blockmedian scale is increased from blockmedian_scale
    so that about N_target values are returned for an area target_area.
    With a lagrangian_frame (in a full-lagrangian fit; see
    altimetryFit.lagrangian_functions.lagrangianFrame), only the data that
    will be in the fit's tile are used, and the scale is set from their
    number, so that about N_target values are in the tile; the no-decimation
    mask is evaluated in lagrangian coordinates.

    With read_shift_estimates, the registration estimates in each DEM's
    _shift_est.h5 file (if there is one) are used: DEMs whose estimates fail
    the tests in apply_DEM_metadata are skipped, and the estimated horizontal
    shift and tilt are applied to the others.  By default (False), the
    _shift_est.h5 files are not read, and the DEMs are used as they are.

    With a DEM_block_screen (altimetryFit.DEM_block_stats.DEMBlockScreen), the
    data of each DEM in the blocks (20-km squares on a fixed grid) where its
    ICESat-2 misfit statistics fail the screen's tests are removed, before the
    decimation; every tile that reads a DEM removes the same blocks.

    With DEM_bias_models (altimetryFit.DEM_bias_tables.DEMBiasModels), each
    DEM's bias from fit_DEM_bias (plane + jitter + stripe) is subtracted
    from its data before the decimation (see apply_DEM_bias_models; DEMs
    without a model are left as they are).

    The time of each DEM is its full acquisition time, from its PGC metadata
    (see DEM_acquisition_time; the metadata are downloaded if they are not
    saved and pgc_url_file lists the DEM), so that DEMs from the same day have
    different times.  The time_range test and remove_overlapping_DEM_data use
    these times.  DEMs are numbered from one more than the largest number in
    sensor_dict, or from altimetryFit.sensors.first_DEM_sensor_number(), if
    that is larger.
    '''

    if DEM_meta_config is None:
        DEM_meta_config={}

    if sensor_dict is None:
        sensor_dict={}

    if problem_DEM_files is None and 'problem_DEM_file' in DEM_meta_config:
        problem_DEM_files=[DEM_meta_config('problem_DEM_file')]

    problem_DEMs = read_problem_DEM_file(gI_files, problem_DEM_files=problem_DEM_files)

    if not isinstance(gI_files, list):
        if os.path.isfile(gI_files):
            gI_files=[gI_files]
        else:
            gI_files=glob.glob(gI_files)

    D=[]
    W_padded={coor:np.maximum(W[coor], 1.e4) for coor in ['x','y']}
    DEM_filetimes={}

    for this_file in gI_files:
        gI_dir = os.path.dirname(this_file)
        try:
            temp = pc.geoIndex().from_file(this_file, read_file=False)\
                .query_xy_box(xy0[0]+np.array([-W_padded['x']/2, W_padded['x']/2]), xy0[1]+np.array([-W_padded['y']/2, W_padded['y']/2]), \
                              get_data=False)
                    #fields=['x','y','z','sigma','time','sensor'])
            if temp is None:
                continue
            for DEM_base in temp.keys():
                if 'plane_mask' in DEM_base:
                    continue
                if get_2m_filename(DEM_base) in problem_DEMs:
                    if VERBOSE:
                        print(f"skipping problem DEM: {DEM_base}")
                    continue
                full_DEM_file = os.path.join(gI_dir, DEM_base)
                this_mod_time = os.stat(full_DEM_file).st_mtime
                if DEM_base not in DEM_filetimes or DEM_filetimes[DEM_base][0] < this_mod_time:
                    #if DEM_base in DEM_filetimes:
                    #    print(DEM_base)
                    DEM_filetimes[DEM_base] = [this_mod_time, full_DEM_file]
        except TypeError:
            if DEBUG:
                print(f"No data found for file: {this_file}")
    DEM_res = np.nan
    # PGC metadata for each DEM file, read for the acquisition times
    DEM_pgc_meta = {}
    time_sources = {'meta':0, 'segment_meta':0, 'filename':0}
    one_day = 1/365.25
    xtrack_re=re.compile(r'_W(\d)W(\d)_')
    for file_time in DEM_filetimes.values():
        if not include_xtrack and xtrack_re.search(os.path.basename(file_time[1])) is not None:
            # cross-track DEMs are not used (checked here, before their metadata are read)
            continue
        this_DEM_time = pc.grid.DEM_year(file_time[1])
        if time_range is not None:
            # first test: this time is from the saved metadata, or is midnight
            # of the date in the filename, within a day of the acquisition time
            if this_DEM_time  < time_range[0]-one_day or this_DEM_time > time_range[1]+one_day:
                continue
        # the full acquisition time, from the DEM's metadata (downloaded if needed)
        this_DEM_time, this_meta, time_source = DEM_acquisition_time(file_time[1], pgc_url_file, VERBOSE=VERBOSE)
        time_sources[time_source] += 1
        if time_range is not None:
            if this_DEM_time  < time_range[0] or this_DEM_time > time_range[1]:
                continue
        temp = pc.grid.data().from_file(file_time[1], bounds = [xy0[0]+np.array([-W['x']/2, W['x']/2]), xy0[1]+np.array([-W['y']/2, W['y']/2])])
        if 'z' not in temp.fields:
            continue
        temp.time = this_DEM_time
        if this_meta is not None:
            DEM_pgc_meta[temp.filename] = this_meta
        try:
            temp.assign(sigma = temp.z[:,:,1])
            temp.z = temp.z[:,:,0]
        except IndexError:
            print(f"problem indexing {temp.filename}")
            continue
        if not np.isfinite(DEM_res):
            if len(temp.x) >= 2:
                DEM_res=temp.x[1]-temp.x[0]
        D.append( temp.as_points())

    if data_sigma_max is not None:
        for Di in D:
            Di.index(Di.sigma < data_sigma_max)

    if VERBOSE:
        print("DEM_res is " + str(DEM_res))
        print("\tread_DEM_data: DEM acquisition times from the DEM's metadata for "
              f"{time_sources['meta']}, from another segment's metadata for {time_sources['segment_meta']}, "
              f"and from the filename date for {time_sources['filename']} DEMs")

    if not include_xtrack:
        D = [ Di for Di in D if xtrack_re.search(Di.filename) is None ]
    if lagrangian_frame is not None:
        # use only the data that will be in the fit's tile (and keep their
        # positions at the epoch, x_epoch and y_epoch, for the no-decimation
        # mask and update_data_for_lagrangian)
        for Di in D:
            lagrangian_frame.select_data(Di)
        D = [Di for Di in D if Di.size > 0]
    if target_area is None:
        target_area=W['x']*W['y']
    if VERBOSE:
        print(f"\tread_DEM_data: found {len(D)} DEMs")
    if D is None:
        return None, sensor_dict

    # DEM numbers follow the altimeter numbers (see altimetryFit.sensors)
    first_key_num=first_DEM_sensor_number()
    if len(sensor_dict) > 0:
        first_key_num=max(first_key_num, int(np.floor(np.max([key for key in sensor_dict.keys()])))+1)
    key_num=0
    temp_sensor_dict=dict()

    if DEM_meta_config is None:
        DEM_meta_config={}

    # check if there is a _plane_mask.tif file for each DEM, edit if needed.  mask_files indicate 1=discard / 0=keep
    for Di in D:
        mask_file = Di.filename.replace('.tif','_plane_mask.tif')
        if os.path.isfile(mask_file):
            keep = pc.grid.data().from_geotif(mask_file).interp(Di.x, Di.y) < 0.1
            Di.index(keep)

    if DEM_block_screen is not None:
        # remove the data in blocks where the DEM's misfit to ICESat-2 is large
        # (see altimetryFit.DEM_block_stats)
        N_before = sum(Di.size for Di in D)
        D = DEM_block_screen.apply(D)
        if VERBOSE:
            N_removed = N_before - sum(Di.size for Di in D)
            print(f"\tread_DEM_data: the DEM block screen removed {N_removed} of {N_before} DEM data "
                  f"(from {len(DEM_block_screen.removed)} DEMs read so far)")

    if DEM_bias_models is not None:
        apply_DEM_bias_models(D, DEM_bias_models, VERBOSE=VERBOSE)

    if D is None or len(D)==0:
        return None, sensor_dict, None

    if DEM_dt_min is not None:
        # new: remove overlapping DEM data.  The DEM times are the full
        # acquisition times (from the metadata), so DEMs from the same day
        # have different times
        bounds=[xy0[0]+np.array([-W['x']/2, W['x']/2]), xy0[1]+np.array([-W['y']/2, W['y']/2])]
        remove_overlapping_DEM_data(D, bounds, 10*DEM_res, dt_min=DEM_dt_min)
        D=[Di for Di in D if Di.size>100]

    # if N_target is specified, adjust the blockmedian scale to avoid reading more than
    # N_target points
    if N_target is not None:
        N_total = np.sum([np.sum(np.isfinite(Di.z)) for Di in D])
        if N_total < 2:
            return None, sensor_dict, None
        N_unique = len(np.unique(np.round(np.concatenate([Di.x+1j*Di.y for Di in D])/DEM_res)))
        overlap = N_total/N_unique # average number of repeats per cell
        if N_total > N_target:
            if lagrangian_frame is None:
                blockmedian_scale = np.maximum(blockmedian_scale, np.sqrt(target_area/(N_target/overlap)))
            else:
                # the data are all in the tile: a DEM covering an area A gives
                # A/scale**2 values, and the data cover N_total*DEM_res**2
                blockmedian_scale = np.maximum(blockmedian_scale, DEM_res*np.sqrt(N_total/N_target))
            if VERBOSE:
                print(f'\t read_DEM_data: DEM blockmedian scale = {np.round(blockmedian_scale)}')

    # copy valid DEMs into a temporary list
    D_temp=[]
    meta_list=[]
    this_sensor_number=-1
    for key_num, Di in enumerate(D):
        this_filename = os.path.basename(Di.filename)

        meta={}
        if read_shift_estimates:
            meta, DEM_meta_config = apply_DEM_metadata(Di, DEM_meta_config)
            if 'skip' in meta and meta['skip']:
                continue
            if lagrangian_frame is not None and meta.get('shift_applied', False):
                # the DEM moved: its positions at the epoch, too
                lagrangian_frame.assign_epoch_xy(Di)
        if blockmedian_scale is not None:
            # data inside the no-decimation mask (if any) are not decimated
            blockmedian_outside_mask(Di, blockmedian_scale, no_decimation_mask, frame=lagrangian_frame)
        if Di.size==0:
            continue
        this_sensor_number += 1
        temp_sensor_dict[this_sensor_number]=this_filename
        Di.assign({'sensor':np.zeros_like(Di.x)+this_sensor_number})
        Di.assign({'sigma_corr':np.zeros_like(Di.x)+sigma_corr})
        if 'sigma' not in Di.fields:
            Di.assign({'sigma':np.zeros_like(Di.x)+0.5})
        D_temp += [Di]

        # get metadata (read above, with the acquisition time, if available)
        if read_basis_vectors:
            if Di.filename in DEM_pgc_meta:
                meta=DEM_pgc_meta[Di.filename]
            else:
                meta=aF.get_pgc(Di.filename, pgc_url_file, targets=['meta'])['meta']
            meta['xform'], meta['poly'] = get_DEM_ATC_xform(meta)
        meta['sensor'] = this_sensor_number
        meta['filename'] = Di.filename
        meta_list += [meta]

    if subset_stack:
        # subset the DEMs so that there is about one per year
        this_bin_width=np.maximum(400, 2*blockmedian_scale)
        DEM_number_list=subset_DEM_stack(D_temp, xy0, W['x'], \
                                         bin_width=this_bin_width,
                                         year_offset=year_offset)
    else:
        DEM_number_list=[int(Di.sensor[0]) for Di in D_temp]

    new_D=[]
    new_meta={}
    for count, num in enumerate(DEM_number_list):
        new_D += [D_temp[num]]
        new_D[-1].sensor[:]=count+first_key_num
        sensor_dict[count+first_key_num] = temp_sensor_dict[num]
        new_meta[count+first_key_num] = meta_list[num]
        new_meta[count+first_key_num]['sensor'] = count+first_key_num

    return new_D, sensor_dict, new_meta

def regen_DEM_meta(xy0, W, data, save_file, gI_files, read_basis_vectors=True,
                   pgc_url_file=None, VERBOSE=False):

    if not isinstance(gI_files, list):
        if os.path.isfile(gI_files):
            gI_files=[gI_files]
        else:
            gI_files=glob.glob(gI_files)
    else:
        gI_list=[]
        for thepath in gI_files:
            gI_list += glob.glob(thepath)
        gI_files=gI_list
    file_list=[]
    for this_file in gI_files:
        pad =np.array([-W['x']/2-5.e4, W['x']/2+5.e4])
        try:
            query = pc.geoIndex().from_file(this_file, read_file=False)\
                    .query_xy_box(xy0[0]+pad,
                                  xy0[1]+pad, \
                                      get_data=False,
                                      full_path=True)
            if query is not None:
                file_list += list(query.keys())
        except Exception as e:
            print(e)
            if VERBOSE:
                print(f"regen_DEM_meta : no DEMs fround for {this_file}")
            pass
    file_dict={os.path.basename(file):file for file in set(file_list)}

    sensor_dict={}
    with h5py.File(save_file,'r') as h5f:
        for key, val in h5f['meta/sensors'].attrs.items():
            thebase=os.path.basename(val)
            #TEST: when rereading tile subsets, not every DEM will be in the file list
            if thebase not in file_dict:
                continue
            this_sensor_number = sensor_from_attr_name(key)
            if 'SETSM' not in thebase:
                continue
            if read_basis_vectors:
                meta=aF.get_pgc(file_dict[thebase], pgc_url_file, targets=['meta'])['meta']
                meta['xform'], meta['poly'] = get_DEM_ATC_xform(meta)
            meta['sensor'] = this_sensor_number
            meta['filename'] = file_dict[thebase]
            sensor_dict[this_sensor_number]  = meta
    return sensor_dict
