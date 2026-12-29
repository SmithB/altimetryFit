#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May  3 15:04:03 2023

@author: ben
"""

import re
import requests
import shutil
import os
import json

## Is this a good place to park the code for making the PGC url dictionary?


def pgc_base_name(filename):
    """
    The PGC name of a strip DEM file: the 2-m strip name, up to the segment
    number (e.g. SETSM_s2s041_WV01_20200213_{id1}_{id2}_2m_lsf_seg1 for
    SETSM_s2s041_WV01_20200213_{id1}_{id2}_32m_lsf_seg1_dem_filt.tif)
    """
    pgc_re = re.compile(r'(SETSM_.*_)\d+m(.*_seg\d+)')
    return '2m'.join(list(pgc_re.search(os.path.basename(filename)).groups()))


def meta_filename(filename):
    """where the PGC metadata (json) of a strip DEM file are saved: the meta directory next to the file's directory"""
    return os.path.join(os.path.dirname(os.path.dirname(filename)), 'meta', pgc_base_name(filename) + '.json')


def get_pgc_url(filename, pgc_url_file):
    """Get the base url for a file at PGC."""
    pgc_base = pgc_base_name(filename)

    # the url ends with the PGC name (a substring test would match seg1 to seg10)
    pgc_url=None
    with open(pgc_url_file,'r') as fh:
        for line in fh:
            if pgc_base in line and line.rstrip().endswith('/' + pgc_base):
                pgc_url=line.rstrip()
                break

    # complain if no entry is in the PGC url file
    if pgc_url is None:
        raise(IndexError(f'No PGC url found in {pgc_url_file} for {pgc_base}'))

    return pgc_url

def download_pgc(filename, pgc_url, extension, file_type='.tif'):
    """Download a file from PGC."""
    pgc_re=re.compile('(SETSM_.*_seg\d+)')
    pgc_base=pgc_re.search(filename).group(1)

    dst_file  = os.path.join(os.path.dirname(filename), pgc_base + extension + file_type)
    if not os.path.isfile(dst_file):
        with requests.get(pgc_url+extension+'.tif', stream=True) as r:
            with open( dst_file ,'wb') as fh:
                shutil.copyfileobj(r.raw, fh)
    return dst_file

def get_meta_from_json(filename, pgc_url):
    """Get the metadata for the filename from the pcg json file."""

    meta_file = meta_filename(filename)

    if os.path.isfile(meta_file):
        with open(meta_file,'r') as fh:
            return json.load(fh)
    else:
        if len(pgc_url)==0:
            raise IndexError('No meta file found, pgc_url must be specified')
        temp=json.loads(
            requests.get(pgc_url+'.json').content)
        if os.path.isdir(os.path.dirname(meta_file)):
            with open(meta_file,'w') as fh:
                json.dump(temp, fh)
        return temp


def get_pgc(filename, pgc_url_file, targets=['url']):
    """
    Get files or data from PGC.

    Parameters
    ----------
    filename : str
        Filename to use to search for PGC files.
    pgc_url_file : str
        Filename for a file containing URLs for each PGC DEM filename.
    targets : list of strings, optional
        Targets to read.  Can include 'url', 'masks', or 'dem'. The default is ['url'].

    Returns
    -------
    out : dict
        Dict containing filenames for saved files.

    """

    out={}
    if bool({'url','masks','dem','mdf'} & set(targets)):
        pgc_url=get_pgc_url(filename, pgc_url_file)
    else:
        pgc_url=''
    if 'url' in targets:
        out['url']=pgc_url

    if 'masks' in targets:
        dst_files={}
        # Code for downloading the full-res masks(not necessary - see the option to read the url with gdal.Warp
        for extension in ['_bitmask','_matchtag']:
            key = extension.replace('_','')
            dst_files[ key ] = download_pgc(filename, pgc_url, extension)
        out['masks']=dst_files

    if 'dem' in targets:
        extension = '_dem'
        out['dem'] = download_pgc(filename, pgc_url, extension)

    if 'mdf' in targets:
        extension = '_mdf'
        out['meta'] = download_pgc(filename, pgc_url, extension, file_type='.txt')

    if 'meta' in targets:
        try:
            out['meta']=get_meta_from_json(filename, pgc_url)
        except IndexError:
            pgc_url=get_pgc_url(filename, pgc_url_file)
            out['meta']=get_meta_from_json(filename, pgc_url)
    return out
