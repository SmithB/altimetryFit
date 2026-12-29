#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fit_DEM_bias.py

Estimate the jitter (along-track), stripe (cross-track), and plane (offset
and tilt) bias of DEMs by comparing them directly with ICESat-2 elevations,
with an elevation-change rate (dh/dt) for each block (20 km by default) of
each DEM.

The ICESat-2 data come from the ATL06 tiles named in a geoIndex source file
(its "ICESat2" entry), or from an ATL06T GeoParquet database
(altimetryData.atl06t): --ATL06T, or the "ICESat2_ATL06T" entry of the
geoIndex source file.  A database is given as its root
(/Volumes/ice1/ben/ATL06T/007/Arctic) or as a release directory holding the
Arctic and Antarctic databases (/Volumes/ice1/ben/ATL06T/007), from which
--Hemisphere chooses.

The model of the ICESat-2 - DEM residuals, r0 = z_IS2 - z_DEM, is
    dh/dt[block] * (t - t_DEM) - bias,
    bias = jitter(x_atc) + stripe(y_atc) + plane(x, y)
fit by weighted least squares with three-sigma editing (the normal
equations: the model has a few hundred parameters).  The plane is fit
explicitly: any plane the jitter and stripe parameters ask for
(skip_plane=0) is replaced by it.

Sign: the bias (jitter, stripe, and plane) is DEM - surface, altimetryFit's
convention (fit_altimetry's jitter_bias: DEM = surface + bias), so the
corrected DEM is DEM - bias.  Before 2026-12-17, fit_DEM_bias's jitter,
stripe, and plane had the opposite sign (ICESat-2 - DEM); the flip is
recorded in its outputs (DEM_bias_tables.SIGN_CONVENTION).  dh/dt is the
surface's rate of elevation change, and has not changed sign.

Ice shelves: with a class mask (--mask_file; BedMachine classes by default:
0 ocean, 1 ice-free land, 2 grounded ice, 3 floating ice, 4 Lake Vostok),
ICESat-2 data over the ocean are not used, data over floating ice are
corrected for the ocean tide (apply_tides, with --tide_model and the flexure
adjustment of --tide_adjustment_file), and so is the DEM's elevation at those
points, at the DEM's time.  A DEM with less than --min_grounded_fraction of
its valid pixels on grounded ice or land is not fit.  Without a tide model,
the data over floating ice are not used.

Several DEMs: fit_DEMs fits a list of DEMs from one ICESat-2 read, over the
union of the DEMs' footprints and time spans; each DEM then takes the data in
its own footprint and within max_dt of its own time.  With --out_dir, the
command fits a group of DEMs (the files given and those listed in --DEM_list)
and writes the group's tables, <out_dir>/models/<group>.parquet and
<out_dir>/blocks/<group>.parquet (see altimetryFit.DEM_bias_tables); a group
whose tables exist is skipped unless --replace.  Without --out_dir, it fits
one DEM, prints the fit's summary, and writes it to --out_file (h5 and json).

@author: ben
"""
import sys
import os

if __name__ == '__main__':
    # run as a script, set the thread counts before numpy loads.  (The
    # fit_DEM_bias.py command gets them from altimetryFit/__init__.py, and an
    # import of this module should not change them.)
    from altimetryFit.set_threads import set_threads
    set_threads()

import json
import time
import types
import traceback
import numpy as np
import h5py
import scipy.linalg
import scipy.sparse as sp
import scipy.ndimage as ndi
import LSsurf as LS
import pointCollection as pc

from altimetryFit.read_optical import find_gI_files
from altimetryFit.read_ICESat2 import read_ICESat2, ATL06T_source, ATL06T_for_hemisphere, in_footprint
from altimetryFit.sensors import laser_key
from altimetryFit.fit_altimetry import get_SRS_proj4
from altimetryFit.read_DEM_data import DEM_acquisition_time, get_2m_filename
from altimetryFit import DEM_bias_tables
from altimetryFit.bias_functions.DEM_jitter_fit import (
    get_ATC_xform, setup_DEM_jitter_fit, parse_jitter_stripe_bias_grids,
    parse_DEM_bias_params_file)


# Defaults mirror default_args/DEM_jitter_bias_params.txt.  The plane is fit
# separately (see PLANE_DEFAULTS), so neither the jitter nor the stripe fit
# has its own.
DEFAULT_JITTER_PARAMS = {
    'res': 500.,
    'expected_rms_bias': 5.,
    'expected_rms_grad': 2.5e-3,
    'skip_plane': 1.,
}
DEFAULT_STRIPE_PARAMS = {
    'res': 500.,
    'expected_rms_bias': 1.,
    'expected_rms_grad': 2e-4,
    'skip_plane': 1.,
}
# the plane: x and y slopes (m/km) and offset (m) about the DEM's along-track origin.  The expected offset is
# large: the offset is effectively free
PLANE_DEFAULTS = {'expected_slope': 0.02, 'expected_offset': 100.}
# dh/dt: one rate for each block of block_size (m) whose data number at least min_points, span at least
# min_span (yr), and fall on at least two days; expected (m/yr) is the weak constraint on each rate
RATE_DEFAULTS = {'block_size': 2.e4, 'expected': 10., 'min_points': 10, 'min_span': 0.25}
# BedMachine mask classes
BEDMACHINE_CLASSES = {'ocean': [0], 'floating': [3]}
# the error (m) added to every ICESat-2 - DEM residual, for the misfit that neither the data's errors (ICESat-2's
# h_li_sigma and sigma_corr, the DEM's error band) nor the model explain.  It is small, so that sigma_extra (from
# the residuals of each fit) sets the size of the misfit and the three-sigma edit follows it.
DEFAULT_SIGMA_CORR = 0.25

STATUS_FIT = 'fit'


def read_DEM(DEM_file):
    """
    Read a DEM geotiff, splitting a 2-band [z, sigma] raster if present.
    """
    DEM = pc.grid.data().from_geotif(DEM_file)
    DEM_sigma = None
    if np.ndim(DEM.z) == 3:
        DEM_sigma = DEM.z[:, :, 1]
        DEM.z = DEM.z[:, :, 0]
    return DEM, DEM_sigma


def ICESat2_sources(geoIndex_source_file=None, ATL06T=None, ATL06T_version=None, hemisphere=1):
    """
    The ICESat-2 sources for read_ICESat2, as (gI_files, ATL06T source).

    Parameters
    ----------
    geoIndex_source_file : str, optional
        JSON file (the format of fit_altimetry's GeoIndex_source_file).  Its
        "ICESat2" entry names ATL06 tiles (geoIndex or tilingSchema globs),
        its "ICESat2_ATL06T" entry an ATL06T database.
    ATL06T : str or dict, optional
        An ATL06T database: its root, or a release directory with Arctic and
        Antarctic databases, or a dict {"root": ..., "version": ...,
        "exclude_incomplete": ...}.  Replaces the ICESat-2 entries of
        geoIndex_source_file.
    ATL06T_version : str, optional
        The database version to read (a version or pin name).  The default
        is the source's own "version", or 'current'.
    hemisphere : int, optional
        1 for the Arctic, -1 for the Antarctic.  Chooses the database in a
        release directory, and must match the database's CRS.

    Returns
    -------
    gI_files : list of str
        ATL06 tile index files (empty when a database is read).
    archive : dict or None
        The ATL06T source, with its root and its version resolved (so that
        the fit records the version it read), or None.
    """
    gI_files, archive = [], None
    if geoIndex_source_file is not None:
        with open(geoIndex_source_file, 'r') as fh:
            geoIndex_dict = json.load(fh)
        gI_files = find_gI_files(geoIndex_dict.get('ICESat2', []))
        archive = geoIndex_dict.get('ICESat2_ATL06T')
    if ATL06T is not None:
        gI_files, archive = [], ATL06T
    if archive is None:
        if len(gI_files) == 0:
            raise ValueError('fit_DEM_bias: no ICESat-2 source: give an ATL06T database, or a geoIndex source file '
                             'with an "ICESat2" or "ICESat2_ATL06T" entry')
        return gI_files, None
    archive = ATL06T_source(archive)
    if ATL06T_version is not None:
        archive['version'] = ATL06T_version
    archive = ATL06T_for_hemisphere(archive, hemisphere)
    from altimetryData import atl06t
    archive['version'] = os.path.basename(atl06t.resolve(archive['root'], archive['version']))
    return gI_files, archive


def DEM_footprint(DEM, res=1000., margin=1):
    """
    The footprint of a DEM's valid data, as a grid of res-sized blocks: 1
    for the blocks with valid (finite) DEM values and the blocks within
    margin blocks of them, 0 elsewhere.  The margin keeps the along-track
    editing and blockmedian of the ICESat-2 data the same near the DEM's
    data as in a read of the whole box.  None if the DEM has no valid data.
    """
    valid = np.isfinite(DEM.z)
    if not np.any(valid):
        return None
    x0 = (np.floor(np.min(DEM.x)/res) - margin)*res
    y0 = (np.floor(np.min(DEM.y)/res) - margin)*res
    nx = int(np.floor(np.max(DEM.x)/res) - np.floor(np.min(DEM.x)/res)) + 1 + 2*margin
    ny = int(np.floor(np.max(DEM.y)/res) - np.floor(np.min(DEM.y)/res)) + 1 + 2*margin
    rows, cols = np.nonzero(valid)
    blocks = np.zeros((ny, nx), dtype=bool)
    blocks[np.floor((np.asarray(DEM.y)[rows] - y0)/res).astype(int),
           np.floor((np.asarray(DEM.x)[cols] - x0)/res).astype(int)] = True
    if margin > 0:
        blocks = ndi.binary_dilation(blocks, structure=np.ones((3, 3), dtype=bool), iterations=int(margin))
    return pc.grid.data().from_dict({'x': x0 + (np.arange(nx) + 0.5)*res,
                                     'y': y0 + (np.arange(ny) + 0.5)*res,
                                     'z': blocks.astype(float)})


def DEM_outline(DEM, res=1000.):
    """
    The outline of a DEM's valid data: the union of the res-sized blocks
    (on multiples of res) that hold valid values, as a shapely Polygon or
    MultiPolygon, or None if the DEM has no valid data.
    """
    import shapely
    footprint = DEM_footprint(DEM, res=res, margin=0)
    if footprint is None:
        return None
    rows, cols = np.nonzero(footprint.z)
    x0, y0 = footprint.x[cols] - res/2, footprint.y[rows] - res/2
    return shapely.union_all(shapely.box(x0, y0, x0 + res, y0 + res)).simplify(0)


def DEM_read_region(DEM, footprint_res=1000.):
    """
    The region of ICESat-2 data a DEM needs: (footprint, box).  With
    footprint_res, the footprint is DEM_footprint (blocks of that size) and
    the box is the extent of its blocks, clipped to the DEM's box (nothing
    beyond the DEM's box is read); otherwise the footprint is None and the
    box is the DEM's.  box is [[xmin, xmax], [ymin, ymax]].  Returns
    (None, None) if the DEM has no valid data.
    """
    XR = np.array([np.nanmin(DEM.x), np.nanmax(DEM.x)])
    YR = np.array([np.nanmin(DEM.y), np.nanmax(DEM.y)])
    if not footprint_res:
        if not np.any(np.isfinite(DEM.z)):
            return None, None
        return None, [XR, YR]
    footprint = DEM_footprint(DEM, res=footprint_res)
    if footprint is None:
        return None, None
    rows, cols = np.nonzero(footprint.z)
    XR = np.clip(np.array([np.min(footprint.x[cols]), np.max(footprint.x[cols])])
                 + footprint_res*np.array([-0.5, 0.5]), XR[0], XR[1])
    YR = np.clip(np.array([np.min(footprint.y[rows]), np.max(footprint.y[rows])])
                 + footprint_res*np.array([-0.5, 0.5]), YR[0], YR[1])
    return footprint, [XR, YR]


def union_footprint(footprints):
    """
    The union of footprint grids (DEM_footprint grids of one resolution, so
    their blocks align), as one grid.
    """
    res = footprints[0].x[1] - footprints[0].x[0]
    x0 = min(fp.x[0] for fp in footprints)
    y0 = min(fp.y[0] for fp in footprints)
    nx = int(np.round((max(fp.x[-1] for fp in footprints) - x0)/res)) + 1
    ny = int(np.round((max(fp.y[-1] for fp in footprints) - y0)/res)) + 1
    z = np.zeros((ny, nx), dtype=bool)
    for fp in footprints:
        if not np.isclose(fp.x[1] - fp.x[0], res):
            raise ValueError('union_footprint: the footprints have different resolutions')
        c0 = int(np.round((fp.x[0] - x0)/res))
        r0 = int(np.round((fp.y[0] - y0)/res))
        z[r0:r0+fp.shape[0], c0:c0+fp.shape[1]] |= np.asarray(fp.z) > 0
    return pc.grid.data().from_dict({'x': x0 + np.arange(nx)*res, 'y': y0 + np.arange(ny)*res,
                                     'z': z.astype(float)})


def read_ICESat2_for_regions(regions, t_range, sources, hemisphere=1, blockmedian_scale=100., fields=()):
    """
    Read the ICESat-2 data for a set of (footprint, box) regions (from
    DEM_read_region) within t_range, in one read: over the union of the
    footprints (or, if any footprint is None, of the boxes) and the box
    holding all the boxes.  fields: the ATL06 fields to return besides
    read_ICESat2's own (x, y, z, time, sigma, sigma_corr, ...); the fit needs
    none.  Returns a pc.data or None.
    """
    boxes = [box for _, box in regions]
    XR = np.array([min(box[0][0] for box in boxes), max(box[0][1] for box in boxes)])
    YR = np.array([min(box[1][0] for box in boxes), max(box[1][1] for box in boxes)])
    footprints = [fp for fp, _ in regions]
    footprint = None
    if all(fp is not None for fp in footprints):
        footprint = footprints[0] if len(footprints) == 1 else union_footprint(footprints)
    xy0 = [np.mean(XR), np.mean(YR)]
    W = {'x': np.diff(XR)[0], 'y': np.diff(YR)[0]}
    gI_files, archive = sources
    D_list = read_ICESat2(xy0, W, list(gI_files), sensor=laser_key()['ICESat2'],
                          archive=archive,
                          SRS_proj4=get_SRS_proj4(hemisphere),
                          cplx_accept_threshold=0.25,
                          blockmedian_scale=blockmedian_scale,
                          t_range=t_range, footprint=footprint, fields=fields)
    D_list = [Di for Di in D_list if Di is not None]
    if len(D_list) == 0:
        return None
    return D_list[0] if len(D_list) == 1 else pc.data().from_list(D_list)


def in_region(D, region):
    """whether each point of D is in a (footprint, box) region"""
    footprint, box = region
    keep = (D.x >= box[0][0]) & (D.x <= box[0][1]) & (D.y >= box[1][0]) & (D.y <= box[1][1])
    if footprint is not None:
        keep[keep] = in_footprint(footprint, D.x[keep], D.y[keep])
    return keep


def read_overlapping_ICESat2(DEM, geoIndex_source_file=None, hemisphere=1,
                             max_dt=1.5, blockmedian_scale=100.,
                             DEM_time=None, sources=None, footprint_res=1000.):
    """
    Read ICESat-2 data overlapping a DEM, using a geoIndex_source_file
    (the same JSON format used by fit_altimetry's GeoIndex_source_file),
    or sources, as ICESat2_sources gives them.

    With footprint_res (m), only the data in the footprint of the DEM's
    valid data (DEM_footprint, in blocks of this size) are read; with
    footprint_res=0 or None, the data in the DEM's whole box.
    """
    region = DEM_read_region(DEM, footprint_res=footprint_res)
    if region[1] is None:
        return None
    if sources is None:
        sources = ICESat2_sources(geoIndex_source_file, hemisphere=hemisphere)
    t_range = None
    if DEM_time is not None and max_dt is not None:
        t_range = [DEM_time - max_dt, DEM_time + max_dt]
    return read_ICESat2_for_regions([region], t_range, sources, hemisphere=hemisphere,
                                    blockmedian_scale=blockmedian_scale)


class ClassMask:
    """
    A surface-class mask (BedMachine classes by default), read in pieces.

    mask_file is a geotif, or a netCDF file with a 'mask' variable (as
    BedMachine's); classes gives the values of 'ocean' and 'floating'
    (lists); every other value is grounded ice or land.
    """
    def __init__(self, mask_file, classes=None, pad=2000.):
        self.mask_file = mask_file
        self.classes = {**BEDMACHINE_CLASSES, **(classes or {})}
        self.pad = pad

    def read(self, XR, YR):
        bounds = [[XR[0] - self.pad, XR[1] + self.pad], [YR[0] - self.pad, YR[1] + self.pad]]
        if self.mask_file.endswith('.nc'):
            M = pc.grid.data().from_nc(self.mask_file, field_mapping={'z': 'mask'}, bounds=bounds)
        else:
            M = pc.grid.data().from_geotif(self.mask_file, bounds=bounds)
            if np.ndim(M.z) == 3:
                M.z = M.z[:, :, 0]
        return M

    @staticmethod
    def values_at(M, x, y, fill=-1):
        """the mask values (nearest cell) at points x, y; fill outside the grid"""
        x, y = np.asarray(x), np.asarray(y)
        dx, dy = M.x[1] - M.x[0], M.y[1] - M.y[0]
        col = np.round((x - M.x[0])/dx).astype(int)
        row = np.round((y - M.y[0])/dy).astype(int)
        good = (col >= 0) & (col < M.shape[1]) & (row >= 0) & (row < M.shape[0])
        out = np.full(x.shape, fill, dtype=float)
        out[good] = np.asarray(M.z)[row[good], col[good]]
        return out

    def classify(self, M, x, y):
        """('ocean', 'floating') boolean arrays for points x, y.  Points off the mask are neither."""
        vals = self.values_at(M, x, y)
        return np.isin(vals, self.classes['ocean']), np.isin(vals, self.classes['floating'])


def DEM_surface_fractions(DEM, mask, decimate=4):
    """
    The fractions of a DEM's valid pixels (every decimate-th row and column)
    that are grounded (ice or land), floating, and ocean, by mask (a
    ClassMask).  All grounded without a mask.
    """
    if mask is None:
        return {'grounded': 1., 'floating': 0., 'ocean': 0.}
    z = np.asarray(DEM.z)[::decimate, ::decimate]
    valid = np.isfinite(z)
    if not np.any(valid):
        return {'grounded': np.nan, 'floating': np.nan, 'ocean': np.nan}
    xg, yg = np.meshgrid(np.asarray(DEM.x)[::decimate], np.asarray(DEM.y)[::decimate])
    M = mask.read([np.min(DEM.x), np.max(DEM.x)], [np.min(DEM.y), np.max(DEM.y)])
    ocean, floating = mask.classify(M, xg[valid], yg[valid])
    return {'grounded': float(np.mean(~ocean & ~floating)), 'floating': float(np.mean(floating)),
            'ocean': float(np.mean(ocean))}


_GRID_EXTENTS = {}


def h5_grid_extent(grid_file):
    """the (x, y) ranges of the nodes of an h5 grid with x and y datasets (cached by file)"""
    if grid_file not in _GRID_EXTENTS:
        with h5py.File(grid_file, 'r') as h5f:
            x, y = np.asarray(h5f['x']), np.asarray(h5f['y'])
        _GRID_EXTENTS[grid_file] = ((float(np.min(x)), float(np.max(x))), (float(np.min(y)), float(np.max(y))))
    return _GRID_EXTENTS[grid_file]


def tide_correction(x, y, t, tide_args, hemisphere=1):
    """
    The ocean tide (m) at points x, y at times t (decimal years), with the
    flexure adjustment if tide_args has one: apply_tides on points that are
    all treated as floating.  tide_args: dict with tide_model,
    tide_directory, and optionally tide_adjustment_file (an h5 grid).
    Points outside the adjustment grid (floating ice that the class mask
    has beyond the grid's extent, e.g. the glaciers of South Georgia and
    the South Sandwich Islands for the Antarctic grid) get the tide
    without the adjustment: apply_tides cannot read the grid where it has
    no nodes.
    """
    from altimetryFit.apply_tides import apply_tides
    if len(x) == 0:
        return np.zeros(0)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float) + np.zeros(len(x))
    adj_file = tide_args.get('tide_adjustment_file')
    if adj_file is not None:
        XRa, YRa = h5_grid_extent(adj_file)
        on_grid = (x >= XRa[0]) & (x <= XRa[1]) & (y >= YRa[0]) & (y <= YRa[1])
        if not np.all(on_grid):
            tide = np.zeros(len(x))
            tide[~on_grid] = tide_correction(x[~on_grid], y[~on_grid], t[~on_grid],
                                             {**tide_args, 'tide_adjustment_file': None}, hemisphere=hemisphere)
            if np.any(on_grid):
                tide[on_grid] = tide_correction(x[on_grid], y[on_grid], t[on_grid], tide_args, hemisphere=hemisphere)
            return tide
    D = pc.data().from_dict({'x': x, 'y': y, 'time': t, 'z': np.zeros(len(x))})
    XR = [np.min(D.x) - 1000., np.max(D.x) + 1000.]
    YR = [np.min(D.y) - 1000., np.max(D.y) + 1000.]
    # every point is treated as floating (they were classified with the class mask)
    all_floating = pc.grid.data().from_dict({'x': np.array(XR), 'y': np.array(YR), 'z': np.ones((2, 2))})
    xy0 = [np.mean(XR), np.mean(YR)]
    W = max(np.diff(XR)[0], np.diff(YR)[0])
    adj_file = tide_args.get('tide_adjustment_file')
    apply_tides(D, xy0, W, tide_mask_data=all_floating, tide_mask_shelf_val=1,
                tide_directory=tide_args.get('tide_directory'), tide_model=tide_args['tide_model'],
                tide_adjustment=adj_file is not None, tide_adjustment_file=adj_file,
                extrapolate=True, cutoff=200, crs=get_SRS_proj4(hemisphere), threads=1)
    # apply_tides subtracted the tide from z
    return -np.asarray(D.z)


def classify_and_correct(D, mask, tide_args=None, hemisphere=1):
    """
    Remove ICESat-2 points over the ocean, flag those over floating ice
    (field 'floating'), and subtract the tide from their elevations (field
    'tide_IS2'); without tide_args, remove the floating points instead.
    Returns D (indexed in place).
    """
    D.assign(floating=np.zeros(D.size), tide_IS2=np.zeros(D.size))
    if mask is None or D.size == 0:
        return D
    M = mask.read([np.min(D.x), np.max(D.x)], [np.min(D.y), np.max(D.y)])
    ocean, floating = mask.classify(M, D.x, D.y)
    if tide_args is None or tide_args.get('tide_model') is None:
        D.index(~ocean & ~floating)
        return D
    D.index(~ocean)
    floating = floating[~ocean]
    if np.any(floating):
        tide = tide_correction(D.x[floating], D.y[floating], D.time[floating], tide_args, hemisphere=hemisphere)
        D.z[floating] -= tide
        D.tide_IS2[floating] = tide
        D.floating[floating] = 1
    return D


def compute_residuals(D, DEM, DEM_sigma=None, sigma_corr=DEFAULT_SIGMA_CORR, max_abs_r0=50., DEM_tide_function=None):
    """
    Compute elevation residuals (r0 = z_IS2 - z_DEM) and a combined sigma
    for each ICESat-2 point, dropping points outside the DEM or with
    unreasonably large residuals.

    DEM_tide_function, if given, gives the tide in the DEM at the DEM's time
    for points of D (0 where it does not apply); it is subtracted from the
    DEM's elevation (field tide_DEM).
    """
    D.assign({'z_dem': DEM.interp(D.x, D.y)})
    D.index(np.isfinite(D.z_dem))

    if DEM_sigma is not None:
        sigma_dem_grid = pc.grid.data().from_dict({'x': DEM.x, 'y': DEM.y, 'z': DEM_sigma})
        sigma_dem = sigma_dem_grid.interp(D.x, D.y)
        sigma_dem[~np.isfinite(sigma_dem)] = 0.
    else:
        sigma_dem = np.zeros(D.size)

    tide_DEM = np.zeros(D.size)
    if DEM_tide_function is not None and D.size > 0:
        tide_DEM = DEM_tide_function(D)
    D.assign({'tide_DEM': tide_DEM})
    D.assign({'r0': D.z - (D.z_dem - tide_DEM)})
    D.assign({'sigma': np.sqrt(D.sigma**2 + D.sigma_corr**2 + sigma_dem**2 + sigma_corr**2)})
    D.index(np.isfinite(D.r0) & (np.abs(D.r0) < max_abs_r0))
    D.assign({'sensor': np.zeros(D.size)})
    return D


def rate_columns(D, t_DEM, block_size=2.e4, min_points=10, min_span=0.25, **kwargs):
    """
    The dh/dt columns of the fit: one for each block of block_size whose
    data number at least min_points, span at least min_span (yr), and fall
    on at least two days; the column holds t - t_DEM for the block's points.
    Returns (CSR matrix, list of (bx, by) block indices: floor(x/block_size),
    floor(y/block_size)).
    """
    if not block_size or D.size == 0:
        return sp.csr_matrix((D.size, 0)), []
    bx = np.floor(D.x/block_size).astype(int)
    by = np.floor(D.y/block_size).astype(int)
    rows, cols, vals, blocks = [], [], [], []
    for (ix, iy) in sorted(set(zip(bx, by))):
        ii = np.flatnonzero((bx == ix) & (by == iy))
        t = D.time[ii]
        if ii.size < min_points or np.ptp(t) < min_span or np.unique(np.round(t*365.25)).size < 2:
            continue
        rows.append(ii)
        cols.append(np.zeros(ii.size, dtype=int) + len(blocks))
        vals.append(t - t_DEM)
        blocks.append((int(ix), int(iy)))
    if len(blocks) == 0:
        return sp.csr_matrix((D.size, 0)), []
    G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(D.size, len(blocks)))
    return G, blocks


def setup_fit(D, DEM_file, xform, t_DEM, jitter_params, stripe_params, plane_params=None, rate_params=None):
    """
    The fitting matrix and constraints of the model of r0 = z_IS2 - z_DEM,
        dh/dt[block] * (t - t_DEM) - (jitter(x_atc) + stripe(y_atc) + plane(x, y))
    the jitter, stripe, and plane columns have a minus sign, so that their
    parameters are the DEM's bias in altimetryFit's convention (DEM =
    surface + bias).

    Returns a dict: Gd (CSR, data x columns), Gc (CSR, constraints x
    columns), expected (constraint sizes), and the column ranges: 'jitter',
    'stripe', 'plane', 'rate' (slices), with the grids, 'rate_blocks', and
    'G_parts' (the CSR matrices of each part, without the minus sign: G_parts
    times the part's parameters is the bias, or the dh/dt term).
    """
    plane_params = {**PLANE_DEFAULTS, **(plane_params or {})}
    rate_params = {**RATE_DEFAULTS, **(rate_params or {})}
    jitter_params = {**jitter_params, 'skip_plane': 1.}
    stripe_params = {**stripe_params, 'skip_plane': 1.}
    Gj, cj, _, grid_j, _, _ = setup_DEM_jitter_fit(D, DEM_file, col_0=0, sensor=0, xform=xform, params={},
                                                   **jitter_params)
    Gs, cs, _, grid_s, _, _ = setup_DEM_jitter_fit(D, DEM_file, col_0=Gj.col_N, sensor=0, xform=xform, params={},
                                                   local_coord_index=1, coord_name='y_atc', fit_name='stripe',
                                                   **stripe_params)
    n_js = Gs.col_N
    G_jitter = Gj.toCSR(col_N=n_js, row_N=D.size)
    G_stripe = Gs.toCSR(col_N=n_js, row_N=D.size)
    x0, y0 = xform['origin']
    G_plane = sp.csr_matrix(np.c_[(D.x - x0)/1000, (D.y - y0)/1000, np.ones(D.size)])
    G_rate, rate_blocks = rate_columns(D, t_DEM, **rate_params)
    n_rate = G_rate.shape[1]
    n_cols = n_js + 3 + n_rate
    # the bias parts enter the model of z_IS2 - z_DEM with a minus sign
    Gd = sp.hstack([-(G_jitter + G_stripe), -G_plane, G_rate]).tocsr()
    Gc_op = LS.lin_op().vstack(cj + cs)
    Gc = sp.vstack([Gc_op.toCSR(col_N=n_cols),
                    sp.hstack([sp.csr_matrix((3 + n_rate, n_js)), sp.eye(3 + n_rate)])]).tocsr()
    expected = np.concatenate([Gc_op.expected,
                               [plane_params['expected_slope'], plane_params['expected_slope'],
                                plane_params['expected_offset']],
                               np.zeros(n_rate) + rate_params['expected']])
    return {'Gd': Gd, 'Gc': Gc, 'expected': expected,
            'jitter': slice(grid_j.col_0, grid_j.col_N), 'stripe': slice(grid_s.col_0, grid_s.col_N),
            'plane': slice(n_js, n_js + 3), 'rate': slice(n_js + 3, n_cols),
            'grids': {grid_j.name: grid_j, grid_s.name: grid_s}, 'rate_blocks': rate_blocks,
            'G_parts': {'jitter': G_jitter, 'stripe': G_stripe, 'plane': G_plane, 'rate': G_rate}}


def robust_solve(r0, sigma, Gd, Gc, expected, max_iterations=10, sigma_extra_masks=None, edit_tol=0.005):
    """
    Weighted least-squares solution of Gd m = r0, with the constraints
    Gc m = 0 (sizes expected), and three-sigma editing: each iteration
    calculates sigma_extra (LSsurf.calc_sigma_extra, separately in each of
    sigma_extra_masks) from the residuals of the data used, and uses the
    data within three sigma (sqrt(sigma^2 + sigma_extra^2)) of the model in
    the next.  Iterations stop when the edit changes by no more than
    max(10, edit_tol N) data (the edit creeps as sigma_extra shrinks, and
    can oscillate; after the first few iterations, the changes move the
    model little), or after max_iterations.  The normal equations are solved (dense: the model has
    a few hundred parameters).

    Returns m, valid (data used in the last solution), sigma_extra (per
    datum), and the number of iterations.
    """
    Wc = sp.diags(1/expected) @ Gc
    Nc = (Wc.T @ Wc).toarray()
    valid = np.ones(r0.size, dtype=bool)
    m = np.zeros(Gd.shape[1])
    sigma_extra = np.zeros(r0.size)
    for iteration in range(max_iterations):
        Wd = sp.diags(valid/sigma) @ Gd
        m = scipy.linalg.solve((Wd.T @ Wd).toarray() + Nc, Wd.T @ (valid*r0/sigma), assume_a='pos')
        r = r0 - Gd @ m
        sigma_extra = LS.calc_sigma_extra(r, sigma, valid, sigma_extra_masks=sigma_extra_masks)
        new_valid = np.abs(r) < 3*np.sqrt(sigma**2 + sigma_extra**2)
        converged = np.sum(new_valid != valid) <= max(10, edit_tol*r0.size)
        if converged or iteration == max_iterations - 1:
            break
        valid = new_valid
    return m, valid, sigma_extra, iteration + 1


def RDE(x):
    """half the 16-84 percentile range"""
    x = np.asarray(x)
    if x.size < 2:
        return np.nan
    return float(np.diff(np.percentile(x, [16, 84]))[0]/2)


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(key): _jsonify(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(val) for val in obj]
    if isinstance(obj, np.ndarray):
        return _jsonify(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    return obj


def write_output(out_file, DEM_file, bias_grids, summary):
    """
    Write the jitter/stripe bias grids to out_file (h5), in the same
    /jitter_bias/sensor_<N>_<jitter|stripe>_<x|y>_atc format read by
    altimetryFit.eval_model.read_DEM_biases, and write a companion .json
    file with the fit summary.  The grids are DEM - surface, the sign of
    fit_altimetry's jitter_bias; the /jitter_bias group's sign_convention
    attribute says so (files written before 2026-12-17 have no such
    attribute and the opposite sign).  The plane is only in the .json.
    """
    if os.path.isfile(out_file):
        os.remove(out_file)

    for name, grid in bias_grids.items():
        group = f'/jitter_bias/{name}'
        attributes = {group: {
            'xform_basis_vectors': np.asarray(grid.xform['basis_vectors']),
            'xform_origin': np.asarray(grid.xform['origin']),
        }}
        grid.to_h5(out_file, group=group, attributes=attributes)

    with h5py.File(out_file, 'a') as h5f:
        h5f.require_group('jitter_bias').attrs['sign_convention'] = DEM_bias_tables.SIGN_CONVENTION
        h5f.require_group('meta/sensors')
        h5f['meta/sensors'].attrs['sensor_0'] = DEM_file
        # eval_model.read_DEM_biases unconditionally reads '/bias' and
        # '/slope_bias'; write empty groups so it can be called on this
        # file's output directly.
        h5f.create_dataset('/bias/ID', data=np.array([], dtype=int))
        h5f.create_dataset('/bias/val', data=np.array([], dtype=float))
        h5f.create_dataset('/slope_bias/sensors', data=np.array([], dtype=int))
        h5f.create_dataset('/slope_bias/x_slope', data=np.array([], dtype=float))
        h5f.create_dataset('/slope_bias/y_slope', data=np.array([], dtype=float))

    json_file = os.path.splitext(out_file)[0] + '.json'
    with open(json_file, 'w') as fh:
        json.dump(_jsonify(summary), fh, indent=2)


def model_params(DEM_bias_params_file=None):
    """
    The jitter and stripe parameters (DEM_bias_params_file over the
    defaults; every plane is replaced by the fit's own), and the url list
    file the parameters name, if any.
    """
    params = parse_DEM_bias_params_file(DEM_bias_params_file) if DEM_bias_params_file is not None else {}
    jitter_params = {**DEFAULT_JITTER_PARAMS,
                     **{key.replace('jitter_', ''): val for key, val in params.items() if key.startswith('jitter_')}}
    stripe_params = {**DEFAULT_STRIPE_PARAMS,
                     **{key.replace('stripe_', ''): val for key, val in params.items() if key.startswith('stripe_')}}
    url_list_file = jitter_params.pop('url_list_file', None)
    url_list_file = stripe_params.pop('url_list_file', url_list_file)
    jitter_params['skip_plane'] = 1.
    stripe_params['skip_plane'] = 1.
    return jitter_params, stripe_params, url_list_file


def prepare_DEM(DEM_file, url_list_file=None, footprint_res=1000., mask=None, keep_DEM=False):
    """
    Read a DEM's along-track transform and acquisition time (from the PGC
    metadata, fetched if need be), its ICESat-2 read region, the fractions
    of its valid pixels that are grounded, floating, and ocean, and the
    outline of its valid data (DEM_outline).  With keep_DEM, the DEM and its sigma are kept (DEM, DEM_sigma; else
    None: fit_DEMs reads them again for the fit, so a group's DEMs are not
    all held in memory).
    """
    DEM, DEM_sigma = read_DEM(DEM_file)
    # get_ATC_xform fetches the DEM's PGC metadata (altimetryFit.get_pgc caches it in a meta directory), from
    # which DEM_acquisition_time takes the acquisition time
    xform, poly = get_ATC_xform(DEM_file, url_list_file, params={})
    t_DEM, _, t_source = DEM_acquisition_time(DEM_file, pgc_url_file=url_list_file)
    region = DEM_read_region(DEM, footprint_res=footprint_res)
    fractions = DEM_surface_fractions(DEM, mask)
    outline = DEM_outline(DEM, res=footprint_res or 1000.)
    if not keep_DEM:
        DEM, DEM_sigma = None, None
    return {'DEM_file': DEM_file, 'DEM': DEM, 'DEM_sigma': DEM_sigma, 'xform': xform, 'poly': poly,
            'DEM_time': float(t_DEM), 't_source': t_source, 'region': region, 'fractions': fractions,
            'outline': outline}


def fit_one_DEM(D, info, jitter_params, stripe_params, plane_params=None, rate_params=None,
                sigma_corr=DEFAULT_SIGMA_CORR, max_iterations=10, tide_args=None, hemisphere=1):
    """
    Fit one DEM's bias model to the ICESat-2 data D (already in its region
    and time span, ocean data removed, floating data tide-corrected; see
    classify_and_correct).  Returns a result dict (see fit_DEMs).
    """
    t_start = time.time()
    DEM_file, t_DEM, xform = info['DEM_file'], info['DEM_time'], info['xform']
    DEM, DEM_sigma = info['DEM'], info['DEM_sigma']
    if DEM is None:
        DEM, DEM_sigma = read_DEM(DEM_file)
    def DEM_tide(Di):
        # the tide in the DEM, at the DEM's time, at the floating points of Di
        tide = np.zeros(Di.size)
        floating = Di.floating > 0
        if np.any(floating):
            tide[floating] = tide_correction(Di.x[floating], Di.y[floating], t_DEM, tide_args, hemisphere=hemisphere)
        return tide
    with_tides = tide_args is not None and tide_args.get('tide_model') is not None
    D = compute_residuals(D, DEM, DEM_sigma=DEM_sigma, sigma_corr=sigma_corr,
                          DEM_tide_function=DEM_tide if with_tides else None)
    if D.size == 0:
        return {'status': 'no_residuals', 'message': 'no valid ICESat-2/DEM residuals'}

    S = setup_fit(D, DEM_file, xform, t_DEM, jitter_params, stripe_params, plane_params=plane_params,
                  rate_params=rate_params)
    if D.size < S['Gd'].shape[1]:
        return {'status': 'too_few_data', 'message': f'{D.size} data for {S["Gd"].shape[1]} parameters'}
    floating = D.floating > 0
    masks = {'grounded': ~floating, 'floating': floating} if np.any(floating) else None
    m, valid, sigma_extra, n_iterations = robust_solve(D.r0, D.sigma, S['Gd'], S['Gc'], S['expected'],
                                                       max_iterations=max_iterations, sigma_extra_masks=masks)
    # the model's parts at the data
    parts = {}
    for key in ['jitter', 'stripe', 'plane', 'rate']:
        cols = S[key]
        G = S['G_parts'][key]
        parts[key] = G[:, cols] @ m[cols] if key in ['jitter', 'stripe'] else G @ m[cols]
    # the bias parts (DEM - surface) and the dh/dt term at the data
    D.assign(bias_jitter=parts['jitter'], bias_stripe=parts['stripe'], bias_plane=parts['plane'],
             dz_rate=parts['rate'], valid=valid.astype(float), sigma_extra=sigma_extra)
    # the residual: ICESat-2 - corrected DEM (DEM - bias) - dh/dt term
    D.assign(r=D.r0 + D.bias_jitter + D.bias_stripe + D.bias_plane - D.dz_rate)

    bias_grids = parse_jitter_stripe_bias_grids(m, types.SimpleNamespace(
        TOC={'cols': {name: np.arange(grid.col_0, grid.col_N) for name, grid in S['grids'].items()}}),
        S['grids'])
    plane = dict(zip(['x_slope', 'y_slope', 'offset'], m[S['plane']].tolist()))
    block_size = {**RATE_DEFAULTS, **(rate_params or {})}['block_size']
    rates = []
    if len(S['rate_blocks']) > 0:
        bx = np.floor(D.x/block_size).astype(int)
        by = np.floor(D.y/block_size).astype(int)
        for (ix, iy), rate in zip(S['rate_blocks'], m[S['rate']]):
            ii = (bx == ix) & (by == iy)
            rates.append({'bx': ix, 'by': iy, 'dh_dt': float(rate), 'N': int(ii.sum()),
                          't_span': float(np.ptp(D.time[ii]))})
    dt = D.time - t_DEM
    stats = {
        'N_points': int(D.size),
        'N_data': int(valid.sum()),
        'N_floating': int(floating.sum()),
        'n_iterations': n_iterations,
        'R0': RDE(D.r0[valid]),
        'R': RDE(D.r[valid]),
        'std_r0': float(np.std(D.r0[valid])),
        'std_r': float(np.std(D.r[valid])),
        'sigma_extra': float(np.median(sigma_extra)),
        'sigma_extra_floating': float(np.median(sigma_extra[floating])) if np.any(floating) else np.nan,
        'jitter_rms': float(np.sqrt(np.mean(m[S['jitter']]**2))),
        'stripe_rms': float(np.sqrt(np.mean(m[S['stripe']]**2))),
        'n_rate_blocks': len(rates),
        'f_after_DEM': float(np.mean(dt > 0)),
        'dt_min': float(np.min(dt)),
        'dt_max': float(np.max(dt)),
        'fit_seconds': time.time() - t_start,
    }
    return {'status': STATUS_FIT, 'message': '', 'bias_grids': bias_grids, 'plane': plane, 'rates': rates,
            'stats': stats, 'data': D, 'model': m}


def fit_DEMs(DEM_files, sources, DEM_bias_params_file=None, hemisphere=1, max_dt=1.5,
             sigma_corr=DEFAULT_SIGMA_CORR,
             blockmedian_scale=100., url_list_file=None, footprint_res=1000., mask=None,
             min_grounded_fraction=0.05, tide_args=None, plane_params=None, rate_params=None,
             max_iterations=10, verbose=False, callback=None, keep_data=True):
    """
    Fit the bias models of several DEMs from one ICESat-2 read.

    Each DEM is prepared (prepare_DEM); those with less than
    min_grounded_fraction of their valid pixels on grounded ice or land
    (by mask) are not fit.  The ICESat-2 data for the others are read in
    one call over the union of their regions (DEM_read_region) and of their
    times +- max_dt; ocean data are removed and floating data tide-corrected
    (classify_and_correct); then each DEM takes the data in its region and
    within max_dt of its time, and is fit (fit_one_DEM).

    Parameters are those of fit_DEM_bias, and sources (from
    ICESat2_sources), mask (a ClassMask or None), tide_args (a dict with
    tide_model, tide_directory, and tide_adjustment_file; None: no tide
    correction, and data over floating ice are not used).  callback, if
    given, is called with each fit's result as soon as it is fit (an
    exception it raises makes the DEM's status 'error'); with keep_data
    False, the result's data and model are then dropped, so that the data
    of a group's fits are not all held in memory.

    Returns a list with a dict for each DEM: DEM_file, key (the strip's 2-m
    name), status ('fit', 'floating_only', 'no_data', 'no_residuals',
    'too_few_data', or 'error'), message, DEM_time, t_source, fractions,
    xform, poly, outline, group_size, group_read_seconds (the time of the
    group's ICESat-2 read), and, for a fit, bias_grids, plane (x_slope and y_slope in
    m/km, offset in m, about xform['origin']), rates (one dict per rate
    block), stats, data (the ICESat-2 data with r0, the bias parts
    bias_jitter, bias_stripe, bias_plane, the dh/dt term dz_rate, the
    residual r = r0 + bias - dz_rate, valid, floating, tide_IS2, tide_DEM),
    and model (the parameter vector).  The bias (bias_grids, plane) is DEM -
    surface: see the module's notes on its sign.
    """
    jitter_params, stripe_params, params_url_file = model_params(DEM_bias_params_file)
    if url_list_file is None:
        url_list_file = params_url_file
    results, infos = [], []
    for DEM_file in DEM_files:
        try:
            key = get_2m_filename(DEM_file)
        except AttributeError:
            key = os.path.basename(DEM_file)
        result = {'DEM_file': DEM_file, 'key': key, 'status': None, 'message': ''}
        results.append(result)
        try:
            info = prepare_DEM(DEM_file, url_list_file=url_list_file, footprint_res=footprint_res, mask=mask)
        except Exception as e:
            result.update(status='error', message=f'prepare: {e!r}')
            if verbose:
                traceback.print_exc()
            continue
        result.update({key: info[key] for key in ['DEM_time', 't_source', 'fractions', 'xform', 'poly', 'outline']})
        if info['region'][1] is None:
            result.update(status='no_data', message='no valid DEM data')
        elif not info['fractions']['grounded'] >= min_grounded_fraction:
            result.update(status='floating_only',
                          message=f"grounded fraction {info['fractions']['grounded']:.3f} < {min_grounded_fraction}")
        else:
            infos.append((result, info))
    for result in results:
        result['group_size'] = len(DEM_files)
    if len(infos) == 0:
        return results

    times = np.array([info['DEM_time'] for _, info in infos])
    t_range = [np.min(times) - max_dt, np.max(times) + max_dt]
    t_read = time.time()
    D_all = read_ICESat2_for_regions([info['region'] for _, info in infos], t_range, sources,
                                     hemisphere=hemisphere, blockmedian_scale=blockmedian_scale)
    if D_all is not None:
        D_all = classify_and_correct(D_all, mask, tide_args=tide_args, hemisphere=hemisphere)
    t_read = time.time() - t_read
    for result in results:
        result['group_read_seconds'] = t_read
    for result, info in infos:
        try:
            if D_all is None or D_all.size == 0:
                result.update(status='no_data', message='no ICESat-2 data')
                continue
            keep = in_region(D_all, info['region']) & (np.abs(D_all.time - info['DEM_time']) <= max_dt)
            if not np.any(keep):
                result.update(status='no_data', message='no ICESat-2 data')
                continue
            result.update(fit_one_DEM(D_all[keep], info, jitter_params, stripe_params,
                                      plane_params=plane_params, rate_params=rate_params, sigma_corr=sigma_corr,
                                      max_iterations=max_iterations, tide_args=tide_args, hemisphere=hemisphere))
        except Exception as e:
            result.update(status='error', message=f'fit: {e!r}')
            if verbose:
                traceback.print_exc()
            continue
        if callback is not None and result['status'] == STATUS_FIT:
            try:
                callback(result)
            except Exception as e:
                result.update(status='error', message=f'callback: {e!r}')
                if verbose:
                    traceback.print_exc()
        if not keep_data:
            result.pop('data', None)
            result.pop('model', None)
    return results


def summary_for_result(result, ICESat2_source=None, footprint_res=None):
    """the JSON-able summary of a fit_DEMs result"""
    summary = {key: result.get(key) for key in ['DEM_file', 'key', 'status', 'message', 'DEM_time', 't_source',
                                                  'fractions', 'plane', 'rates', 'stats', 'poly']}
    if result.get('xform') is not None:
        summary['xform'] = {'origin': np.asarray(result['xform']['origin']),
                            'basis_vectors': np.asarray(result['xform']['basis_vectors'])}
    summary['ICESat2_source'] = ICESat2_source
    summary['footprint_res'] = footprint_res
    summary['sign_convention'] = DEM_bias_tables.SIGN_CONVENTION
    return summary


def setup_inputs(geoIndex_source_file=None, ATL06T=None, ATL06T_version=None, hemisphere=1, mask_file=None,
                 mask_classes=None, tide_model=None, tide_directory=None, tide_adjustment_file=None):
    """
    The ICESat-2 sources (ICESat2_sources) and their description, the tide
    arguments (the model is checked), and the class mask, for fit_DEMs.
    Returns (sources, ICESat2_source, tide_args, mask).
    """
    # resolve the ICESat-2 source (and the database version) before reading any DEM
    sources = ICESat2_sources(geoIndex_source_file, ATL06T=ATL06T, ATL06T_version=ATL06T_version,
                              hemisphere=hemisphere)
    ICESat2_source = sources[1] if sources[1] is not None else {'geoIndex_source_file': geoIndex_source_file}
    if sources[1] is not None:
        print(f"fit_DEM_bias: ICESat-2 from ATL06T {ICESat2_source['root']}, version {ICESat2_source['version']}")
    tide_args = None
    if tide_model is not None:
        from altimetryFit.apply_tides import check_tide_model
        check_tide_model(tide_model, tide_directory)
        tide_args = {'tide_model': tide_model, 'tide_directory': tide_directory,
                     'tide_adjustment_file': tide_adjustment_file}
    mask = ClassMask(mask_file, classes=mask_classes) if mask_file is not None else None
    return sources, ICESat2_source, tide_args, mask


def fit_DEM_bias(DEM_file, geoIndex_source_file=None, DEM_bias_params_file=None,
                 hemisphere=1, max_dt=1.5, sigma_corr=DEFAULT_SIGMA_CORR,
                 blockmedian_scale=100., url_list_file=None, out_file=None,
                 ATL06T=None, ATL06T_version=None, footprint_res=1000.,
                 mask_file=None, mask_classes=None, min_grounded_fraction=0.05, tide_model=None,
                 tide_directory=None, tide_adjustment_file=None, plane_params=None, rate_params=None,
                 max_iterations=10):
    """
    Estimate the jitter, stripe, plane, and dh/dt parameters for a single DEM.

    Parameters
    ----------
    DEM_file : str
        DEM geotiff filename.
    geoIndex_source_file : str, optional
        JSON file mapping data-type names to geoIndex glob patterns, as used
        by fit_altimetry.py.  Its 'ICESat2' entry (ATL06 tiles) or
        'ICESat2_ATL06T' entry (an ATL06T database) is used.
    DEM_bias_params_file : str, optional
        key=value file giving jitter_*/stripe_* parameters for
        setup_DEM_jitter_fit (see default_args/DEM_jitter_bias_params.txt).
        If not given, DEFAULT_JITTER_PARAMS/DEFAULT_STRIPE_PARAMS are used.
        Their planes (skip_plane) are ignored: the plane is fit separately.
    hemisphere : int, optional
        1 for Greenland, -1 for Antarctica.  The default is 1.
    max_dt : float, optional
        ICESat-2 data are restricted to within this many years of the DEM's
        acquisition date.  The default is 1.5.
    sigma_corr : float, optional
        Additional uncertainty (m) added in quadrature to the ICESat-2/DEM
        residuals.  The default is DEFAULT_SIGMA_CORR (0.25).
    blockmedian_scale : float, optional
        Blockmedian scale (m) applied to the ICESat-2 data.  The default is 100.
    url_list_file : str, optional
        File giving the PGC url for each DEM filename, used to compute the
        along-track/cross-track transform.  If not given, falls back to the
        'jitter_url_list_file'/'stripe_url_list_file' entry in
        DEM_bias_params_file.
    out_file : str, optional
        If given, write the bias grids to this h5 file (in the format read
        by altimetryFit.eval_model.read_DEM_biases) and a companion .json
        file with the fit summary.
    ATL06T : str or dict, optional
        ATL06T GeoParquet database to read the ICESat-2 data from: its root,
        or a release directory with Arctic and Antarctic databases (chosen by
        hemisphere).  Replaces the ICESat-2 entries of geoIndex_source_file.
        See ICESat2_sources.
    ATL06T_version : str, optional
        Version (or pin name) of the ATL06T database.  The default is the
        version current when the fit starts.
    footprint_res : float, optional
        ICESat-2 data are read only in the footprint of the DEM's valid
        data: the blocks of this size (m) that hold valid DEM values, and
        the blocks next to them.  0 or None reads the DEM's whole box.  The
        default is 1000.
    mask_file : str, optional
        Surface-class mask (geotif, or netCDF with a 'mask' variable).  See
        ClassMask; mask_classes overrides its 'ocean' and 'floating' values
        (BedMachine's by default).  Without one, every datum is used, with
        no tide correction.
    min_grounded_fraction : float, optional
        DEMs with less than this fraction of their valid pixels on grounded
        ice or land are not fit.  The default is 0.05.
    tide_model, tide_directory, tide_adjustment_file : str, optional
        The tide model (e.g. CATS2008), its directory, and the flexure
        adjustment grid, for the data over floating ice (see apply_tides).
        With a mask but no tide model, data over floating ice are not used.
    plane_params, rate_params : dict, optional
        Override PLANE_DEFAULTS and RATE_DEFAULTS (block_size=0: no dh/dt).
    max_iterations : int, optional
        Most iterations of the three-sigma edit.  The default is 10.

    Returns
    -------
    result : dict
        'bias_grids' : dict of pc.grid.data, keyed by
            'sensor_0_jitter_x_atc' / 'sensor_0_stripe_y_atc': the bias,
            DEM - surface (altimetryFit's sign; the opposite of
            fit_DEM_bias before 2026-12-17).
        'summary' : dict of fit-quality statistics, the plane and rate
            parameters, the along-track/cross-track transform, and the
            ICESat-2 source ('ICESat2_source': the ATL06T root and version,
            or the geoIndex_source_file).
        'data' : pc.data, the ICESat-2/DEM residual data used in the fit,
            with the bias parts at each point (bias_jitter, bias_stripe,
            bias_plane; DEM - surface), the dh/dt term dz_rate, and the
            residual r = r0 + bias - dz_rate.
        'valid' : boolean array, the data used in the final iteration.
        'model' : numpy array, the full model-parameter vector.
    """
    sources, ICESat2_source, tide_args, mask = setup_inputs(
        geoIndex_source_file, ATL06T=ATL06T, ATL06T_version=ATL06T_version, hemisphere=hemisphere,
        mask_file=mask_file, mask_classes=mask_classes, tide_model=tide_model, tide_directory=tide_directory,
        tide_adjustment_file=tide_adjustment_file)
    result = fit_DEMs([DEM_file], sources, DEM_bias_params_file=DEM_bias_params_file, hemisphere=hemisphere,
                      max_dt=max_dt, sigma_corr=sigma_corr, blockmedian_scale=blockmedian_scale,
                      url_list_file=url_list_file, footprint_res=footprint_res, mask=mask,
                      min_grounded_fraction=min_grounded_fraction, tide_args=tide_args,
                      plane_params=plane_params, rate_params=rate_params, max_iterations=max_iterations,
                      verbose=True)[0]
    if result['status'] != STATUS_FIT:
        raise ValueError(f"fit_DEM_bias: {DEM_file}: {result['status']}: {result['message']}")
    summary = summary_for_result(result, ICESat2_source=ICESat2_source, footprint_res=footprint_res)
    summary['tide'] = tide_args
    summary['mask_file'] = mask_file
    if out_file is not None:
        write_output(out_file, DEM_file, result['bias_grids'], summary)
    return {'bias_grids': result['bias_grids'],
            'summary': summary,
            'data': result['data'],
            'valid': result['data'].valid > 0,
            'model': result['model']}


def fit_DEM_group(DEM_files, out_dir, group, geoIndex_source_file=None, DEM_bias_params_file=None,
                  hemisphere=1, max_dt=1.5, sigma_corr=DEFAULT_SIGMA_CORR, blockmedian_scale=100.,
                  url_list_file=None, ATL06T=None, ATL06T_version=None, footprint_res=1000., mask_file=None,
                  mask_classes=None, min_grounded_fraction=0.05, tide_model=None, tide_directory=None,
                  tide_adjustment_file=None, plane_params=None, rate_params=None, max_iterations=10,
                  replace=False, save_points=False, verbose=False):
    """
    Fit a group of DEMs from one ICESat-2 read (fit_DEMs) and write the
    group's tables (DEM_bias_tables.write_job): models (a row for every DEM)
    and blocks (rows for the blocks of each fit, of the dh/dt block size,
    or 20 km without dh/dt), and, with save_points, the fits' ICESat-2 data.
    A group whose tables exist is skipped unless replace.  Parameters are
    those of fit_DEM_bias.  Returns the fit_DEMs results (without their
    data), or None if the group was skipped.
    """
    if not replace and DEM_bias_tables.job_done(out_dir, group):
        print(f'fit_DEM_bias: group {group} is done in {out_dir}; skipped')
        return None
    sources, ICESat2_source, tide_args, mask = setup_inputs(
        geoIndex_source_file, ATL06T=ATL06T, ATL06T_version=ATL06T_version, hemisphere=hemisphere,
        mask_file=mask_file, mask_classes=mask_classes, tide_model=tide_model, tide_directory=tide_directory,
        tide_adjustment_file=tide_adjustment_file)
    jitter_params, stripe_params, params_url_file = model_params(DEM_bias_params_file)
    plane_params = {**PLANE_DEFAULTS, **(plane_params or {})}
    rate_params = {**RATE_DEFAULTS, **(rate_params or {})}
    block_size = rate_params['block_size'] or RATE_DEFAULTS['block_size']
    fit_params = {'hemisphere': hemisphere, 'max_dt': max_dt, 'sigma_corr': sigma_corr,
                  'blockmedian_scale': blockmedian_scale, 'footprint_res': footprint_res,
                  'min_grounded_fraction': min_grounded_fraction, 'max_iterations': max_iterations,
                  'jitter': jitter_params, 'stripe': stripe_params, 'plane': plane_params, 'rate': rate_params,
                  'block_size': block_size, 'DEM_bias_params_file': DEM_bias_params_file,
                  'url_list_file': url_list_file or params_url_file, 'mask_file': mask_file,
                  'mask_classes': mask.classes if mask is not None else None, 'tide': tide_args,
                  'ICESat2_source': ICESat2_source}
    run = {'group': group, 'ATL06T_root': ICESat2_source.get('root'),
           'ATL06T_version': ICESat2_source.get('version'), 'altimetryFit_commit': DEM_bias_tables.code_version(),
           'fit_params': json.dumps(_jsonify(fit_params))}
    blocks, points = [], ([] if save_points else None)

    def tables(result):
        # the block rows (and points) of each fit, made while its data are in memory
        rows = DEM_bias_tables.block_rows(result, block_size=block_size, group=group)
        pts = DEM_bias_tables.point_table(result) if save_points else None
        blocks.extend(rows)
        if save_points:
            points.append(pts)
    results = fit_DEMs(DEM_files, sources, DEM_bias_params_file=DEM_bias_params_file, hemisphere=hemisphere,
                       max_dt=max_dt, sigma_corr=sigma_corr, blockmedian_scale=blockmedian_scale,
                       url_list_file=url_list_file, footprint_res=footprint_res, mask=mask,
                       min_grounded_fraction=min_grounded_fraction, tide_args=tide_args,
                       plane_params=plane_params, rate_params=rate_params, max_iterations=max_iterations,
                       verbose=verbose, callback=tables, keep_data=False)
    models = [DEM_bias_tables.model_row(result, run, rate_block_size=rate_params['block_size'])
              for result in results]
    # a DEM whose block rows failed (status 'error' from the callback) has none
    fit_keys = {result['key'] for result in results if result['status'] == STATUS_FIT}
    blocks = [row for row in blocks if row['key'] in fit_keys]
    DEM_bias_tables.write_job(out_dir, group, models, blocks, point_tables=points, hemisphere=hemisphere,
                              run_info={key: val for key, val in run.items() if key != 'fit_params'}
                              | {'fit_params': json.loads(run['fit_params']),
                                 'sign_convention': DEM_bias_tables.SIGN_CONVENTION})
    counts = {}
    for result in results:
        counts[result['status']] = counts.get(result['status'], 0) + 1
    print(f'fit_DEM_bias: group {group}: {len(results)} DEMs (' + ', '.join(f'{k}: {n}' for k, n in counts.items())
          + f'), {len(blocks)} blocks, ICESat-2 read {results[0].get("group_read_seconds", 0):.1f} s')
    return results


def parse_inputs(argv):
    import argparse
    parser = argparse.ArgumentParser(
        description='Estimate jitter, stripe, plane and dh/dt bias parameters for a DEM, or for a group of DEMs '
                    '(--out_dir) from one ICESat-2 read.',
        fromfile_prefix_chars='@')
    parser.add_argument('DEM_files', type=str, nargs='*', help='DEM filenames')
    parser.add_argument('--DEM_list', type=str, help='file listing DEM files, one per line (# starts a comment)')
    parser.add_argument('--out_dir', type=str,
                        help='fit the DEMs as a group and write <out_dir>/models/<group>.parquet and '
                             '<out_dir>/blocks/<group>.parquet')
    parser.add_argument('--group', type=str,
                        help='name of the group (default: the name of --DEM_list without its extension)')
    parser.add_argument('--replace', action='store_true', help="refit a group whose tables exist")
    parser.add_argument('--save_points', action='store_true',
                        help='also write the ICESat-2 data of the fits, <out_dir>/points/<group>.parquet')
    parser.add_argument('--verbose', '-v', action='store_true', help='print the tracebacks of failed DEMs')
    parser.add_argument('--geoIndex_source_file', '-g', type=str,
                        help='JSON file giving geoIndex glob patterns for each data type: its "ICESat2" entry '
                             '(ATL06 tiles) or "ICESat2_ATL06T" entry (an ATL06T database) is used')
    parser.add_argument('--ATL06T', type=str,
                        help='ATL06T GeoParquet database to read ICESat-2 from: a database root (e.g. '
                             '/Volumes/ice1/ben/ATL06T/007/Arctic), or a release directory with Arctic and Antarctic '
                             'databases (e.g. /Volumes/ice1/ben/ATL06T/007), from which --Hemisphere chooses.  '
                             'Replaces the ICESat-2 entries of --geoIndex_source_file')
    parser.add_argument('--ATL06T_version', type=str,
                        help='version (e.g. v2026-12-16) or pin name of the ATL06T database.  The default is the '
                             'version current when the fit starts')
    parser.add_argument('--DEM_grid_bias_params_file', type=str,
                        help='file containing key=value DEM bias parameters (jitter_*/stripe_* prefixes); their '
                             'planes are ignored (the plane is fit separately)')
    parser.add_argument('--url_list_file', '-u', type=str,
                        help='File containing the PGC url for each DEM filename')
    parser.add_argument('--Hemisphere', '-H', type=int, default=1,
                        help='hemisphere: -1=Antarctica, 1=Greenland')
    parser.add_argument('--max_dt', type=float, default=1.5,
                        help='ICESat-2 data are restricted to within this many years of the DEM acquisition date')
    parser.add_argument('--sigma_corr', type=float, default=DEFAULT_SIGMA_CORR,
                        help='additional uncertainty (m) added in quadrature to the ICESat-2/DEM residuals (default '
                             f'{DEFAULT_SIGMA_CORR})')
    parser.add_argument('--footprint_res', type=float, default=1000.,
                        help='read ICESat-2 data only in the blocks of this size (m) that hold valid DEM data, and '
                             'the blocks next to them; 0 reads the whole box of the DEM')
    parser.add_argument('--blockmedian_scale', type=float, default=100.,
                        help='blockmedian scale (m) for the ICESat-2 data')
    parser.add_argument('--mask_file', type=str,
                        help='surface-class mask (geotif, or netCDF with a "mask" variable; BedMachine classes): '
                             'data over the ocean are not used, data over floating ice are tide-corrected')
    parser.add_argument('--ocean_vals', type=float, nargs='+', default=BEDMACHINE_CLASSES['ocean'],
                        help='mask values of the ocean')
    parser.add_argument('--floating_vals', type=float, nargs='+', default=BEDMACHINE_CLASSES['floating'],
                        help='mask values of floating ice')
    parser.add_argument('--min_grounded_fraction', type=float, default=0.05,
                        help='DEMs with less than this fraction of their valid pixels on grounded ice or land are '
                             'not fit')
    parser.add_argument('--tide_model', type=str, help='tide model for the data over floating ice (e.g. CATS2008)')
    parser.add_argument('--tide_directory', type=str, help='directory of the tide models')
    parser.add_argument('--tide_adjustment_file', type=str, help='grid of tide-flexure adjustment factors')
    parser.add_argument('--rate_block_size', type=float, default=RATE_DEFAULTS['block_size'],
                        help='size (m) of the blocks with their own dh/dt; 0: no dh/dt')
    parser.add_argument('--expected_rate', type=float, default=RATE_DEFAULTS['expected'],
                        help='expected size (m/yr) of each dh/dt (a weak constraint)')
    parser.add_argument('--max_iterations', type=int, default=10, help='most iterations of the three-sigma edit')
    parser.add_argument('--out_file', '-o', type=str,
                        help='output h5 file for a single DEM (a companion .json file with the fit summary is '
                             'also written)')
    parser.add_argument('--THREADS', type=int, default=1, help='number of threads to use')
    args = parser.parse_args(argv)
    if args.geoIndex_source_file is None and args.ATL06T is None:
        parser.error('give --ATL06T or --geoIndex_source_file')
    if args.DEM_list is not None:
        with open(args.DEM_list) as fh:
            args.DEM_files += [line.strip() for line in fh if line.strip() and not line.strip().startswith('#')]
    if len(args.DEM_files) == 0:
        parser.error('no DEM files')
    if args.out_dir is None:
        if len(args.DEM_files) > 1:
            parser.error('several DEMs: give --out_dir')
    else:
        if args.out_file is not None:
            parser.error('--out_file is for a single DEM without --out_dir')
        if args.group is None:
            if args.DEM_list is None:
                parser.error('give --group (or --DEM_list, whose name is the default)')
            args.group = os.path.splitext(os.path.basename(args.DEM_list))[0]
    return args


def main(argv=None):
    args = parse_inputs(argv if argv is not None else sys.argv[1:])
    kwargs = dict(DEM_bias_params_file=args.DEM_grid_bias_params_file, hemisphere=args.Hemisphere,
                  max_dt=args.max_dt, sigma_corr=args.sigma_corr, blockmedian_scale=args.blockmedian_scale,
                  url_list_file=args.url_list_file, ATL06T=args.ATL06T, ATL06T_version=args.ATL06T_version,
                  footprint_res=args.footprint_res, mask_file=args.mask_file,
                  mask_classes={'ocean': args.ocean_vals, 'floating': args.floating_vals},
                  min_grounded_fraction=args.min_grounded_fraction, tide_model=args.tide_model,
                  tide_directory=args.tide_directory, tide_adjustment_file=args.tide_adjustment_file,
                  rate_params={'block_size': args.rate_block_size, 'expected': args.expected_rate},
                  max_iterations=args.max_iterations)
    if args.out_dir is not None:
        fit_DEM_group(args.DEM_files, args.out_dir, args.group, geoIndex_source_file=args.geoIndex_source_file,
                      replace=args.replace, save_points=args.save_points, verbose=args.verbose, **kwargs)
        return
    result = fit_DEM_bias(args.DEM_files[0], args.geoIndex_source_file, out_file=args.out_file, **kwargs)
    print(json.dumps(_jsonify(result['summary']), indent=2))


if __name__ == '__main__':
    main()
