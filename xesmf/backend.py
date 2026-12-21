"""
Backend for xESMF. This module wraps ESMPy's complicated API and can create
ESMF Regrid objects only using the Grid, LocStream and Mesh objects.

General idea:

1) Only use pure numpy array in this low-level backend. xarray should only be
used in higher-level APIs which interface with this low-level backend.

2) Use simple, procedural programming here. Because ESMPy Classes are
complicated enough, building new Classes will make debugging very difficult.

3) Add some basic error checking in this wrapper level.
ESMPy is hard to debug because the program often dies in the Fortran level.
So it would be helpful to catch some common mistakes in Python level.
"""

import os
from collections.abc import Sequence

from .util import warn_f_contiguous

try:
    import esmpy as ESMF
except ImportError:
    import ESMF


def esmf_regrid_build(  # noqa: C901
    sourcegrid,
    destgrid,
    method,
    filename=None,
    extra_dims=None,
    extrap_method=None,
    extrap_dist_exponent=None,
    extrap_num_src_pnts=None,
    extrap_num_levels=None,
    ignore_degenerate=None,
    vector_regrid=None,
    source_mesh_loc=None,
    dest_mesh_loc=None,
):
    """
    Create an ESMF.Regrid object, containing regridding weights.

    Parameters
    ----------
    sourcegrid, destgrid : Grid, Mesh or LocStream object
        Source and destination grids.

        Should be the wrappers in :py:mod:`xESMF.core`,
        but ESMPy's original classes are also supported.

    method : str
        Regridding method. Options are

        - 'bilinear'
        - 'conservative', **need grid corner information**
        - 'conservative_2nd', **need grid corner information; may overshoot**
        - 'conservative_normed', **need grid corner information**
        - 'patch'
        - 'nearest_s2d'
        - 'nearest_d2s'

    filename : str, optional
        Save the weights to this netCDF file.
        Require ESMPy 7.1.1 or newer and a parallel IO enabled ESMF.
        Saving weights here is not needed for xESMF.

    extra_dims : a list of integers, optional
        Extra dimensions (e.g. time or levels) in the data field

        This does NOT affect offline weight file, only affects online regrid.

        Extra dimensions will be stacked to the fastest-changing dimensions,
        i.e. following Fortran-like instead of C-like conventions.
        For example, if extra_dims=[Nlev, Ntime], then the data field dimension
        will be [Nlon, Nlat, Nlev, Ntime]

    extrap_method : str, optional
        Extrapolation method. Options are

        - 'inverse_dist'
        - 'nearest_s2d'
        - 'creep_fill'

    extrap_dist_exponent : float, optional
        The exponent to raise the distance to when calculating weights for the
        extrapolation method. If none are specified, defaults to 2.0

    extrap_num_src_pnts : int, optional
        The number of source points to use for the extrapolation methods
        that use more than one source point. If none are specified, defaults to 8

    extrap_num_levels : int, optional
        Number of extrapolation levels to apply for the 'creep_fill' method.

        The creep fill algorithm iteratively fills unmapped target points by
        propagating values from neighboring mapped cells. Each level corresponds
        to one iteration of this filling process. Larger values allow extrapolation
        to reach farther into unmapped regions, but may increase computational cost
        and smoothness of the result.

        Required when ``extrap_method='creep_fill'``.

    ignore_degenerate : bool, optional
        If False (default), raise error if grids contain degenerated cells
        (i.e. triangles or lines, instead of quadrilaterals)

    vector_regrid : bool, optional
        If True, treat a single extra (non-spatial) dimension in the source and
        destination data fields as the components of a vector. (If True and
        there is more than one extra dimension in either the source or
        destination data fields, an error will be raised.) If not specified,
        defaults to False.

        Only vector dimensions of size 2 are supported. The first entry is
        interpreted as the east component and the second as the north component.
        i.e., ``extra_dims`` must be ``[2]``.

        Requires ESMPy 8.9.0 or newer.

    source_mesh_loc, dest_mesh_loc : ESMF.MeshLoc, optional
        Mesh location used when creating ESMF fields on mesh inputs. ``'face'``
        and ``'element'`` create fields on mesh elements; ``'node'`` creates
        fields on mesh nodes.

        If not given and the source or dest is a :py:class:`xesmf.core.Mesh` object, it's `mesh_location`
        property is used. Defaults to elements.


    Returns
    -------
    regrid : ESMF.Regrid object

    """

    # use shorter, clearer names for options in ESMF.RegridMethod
    method_dict = {
        'bilinear': ESMF.RegridMethod.BILINEAR,
        'conservative': ESMF.RegridMethod.CONSERVE,
        'conservative_2nd': ESMF.RegridMethod.CONSERVE_2ND,
        'conservative_normed': ESMF.RegridMethod.CONSERVE,
        'patch': ESMF.RegridMethod.PATCH,
        'nearest_s2d': ESMF.RegridMethod.NEAREST_STOD,
        'nearest_d2s': ESMF.RegridMethod.NEAREST_DTOS,
    }
    try:
        esmf_regrid_method = method_dict[method]
    except Exception:
        raise ValueError('method should be chosen from ' '{}'.format(list(method_dict.keys())))

    # use shorter, clearer names for options in ESMF.ExtrapMethod
    extrap_dict = {
        'inverse_dist': ESMF.ExtrapMethod.NEAREST_IDAVG,
        'nearest_s2d': ESMF.ExtrapMethod.NEAREST_STOD,
        'creep_fill': ESMF.ExtrapMethod.CREEP_FILL,
        None: None,
    }
    try:
        esmf_extrap_method = extrap_dict[extrap_method]
    except KeyError:
        raise KeyError(
            '`extrap_method` should be chosen from ' '{}'.format(list(extrap_dict.keys()))
        )
    # CREEP_FILL requires a finite number of fill levels and is unsupported
    # for conservative regridding methods.
    if extrap_method == 'creep_fill':
        if extrap_num_levels is None:
            raise ValueError(
                '`extrap_num_levels` must be provided when `extrap_method="creep_fill"`.'
            )
        if method in ['conservative', 'conservative_2nd', 'conservative_normed']:
            raise ValueError(
                '`extrap_method="creep_fill"` is not supported with conservative regridding methods.'
            )
    # until ESMPy updates ESMP_FieldRegridStoreFile, extrapolation is not possible
    # if files are written on disk
    if (extrap_method is not None) & (filename is not None):
        raise ValueError('`extrap_method` cannot be used along with `filename`.')

    # conservative regridding needs cell corner information
    if method in ['conservative', 'conservative_2nd', 'conservative_normed']:
        if not isinstance(sourcegrid, ESMF.Mesh) and not sourcegrid.has_corners:
            raise ValueError(
                'source grid has no corner information. ' 'cannot use conservative regridding.'
            )
        if not isinstance(destgrid, ESMF.Mesh) and not destgrid.has_corners:
            raise ValueError(
                'destination grid has no corner information. ' 'cannot use conservative regridding.'
            )

    if vector_regrid:
        # Check this ESMPy requirement in order to give a more helpful error message if it
        # isn't met
        if not (isinstance(extra_dims, Sequence) and len(extra_dims) == 1 and extra_dims[0] == 2):
            raise ValueError('`vector_regrid` currently requires `extra_dims` to be `[2]`')

    # ESMF.Regrid requires Field (Grid+data) as input, not just Grid.
    # Extra dimensions are specified when constructing the Field objects,
    # not when constructing the Regrid object later on.
    if isinstance(sourcegrid, ESMF.Mesh):
        if source_mesh_loc is None and hasattr(sourcegrid, 'mesh_location'):
            source_mesh_loc = sourcegrid.mesh_location
        sourcefield = ESMF.Field(sourcegrid, meshloc=source_mesh_loc, ndbounds=extra_dims)
    else:
        sourcefield = ESMF.Field(sourcegrid, ndbounds=extra_dims)
    if isinstance(destgrid, ESMF.Mesh):
        if dest_mesh_loc is None and hasattr(destgrid, 'mesh_location'):
            dest_mesh_loc = destgrid.mesh_location
        destfield = ESMF.Field(destgrid, meshloc=dest_mesh_loc, ndbounds=extra_dims)
    else:
        destfield = ESMF.Field(destgrid, ndbounds=extra_dims)

    # ESMF bug? when using locstream objects, options src_mask_values
    # and dst_mask_values produce runtime errors
    allow_masked_values = True
    if isinstance(sourcefield.grid, ESMF.LocStream):
        allow_masked_values = False
    if isinstance(destfield.grid, ESMF.LocStream):
        allow_masked_values = False

    # ESMPy will throw an incomprehensive error if the weight file
    # already exists. Better to catch it here!
    if filename is not None:
        assert not os.path.exists(
            filename
        ), 'Weight file already exists! Please remove it or use a new name.'

    # re-normalize conservative regridding results
    # https://github.com/JiaweiZhuang/xESMF/issues/17
    if method == 'conservative_normed':
        norm_type = ESMF.NormType.FRACAREA
    else:
        norm_type = ESMF.NormType.DSTAREA

    # Calculate regridding weights.
    # Must set unmapped_action to IGNORE, otherwise the function will fail,
    # if the destination grid is larger than the source grid.
    kwargs = dict(
        filename=filename,
        regrid_method=esmf_regrid_method,
        unmapped_action=ESMF.UnmappedAction.IGNORE,
        ignore_degenerate=ignore_degenerate,
        norm_type=norm_type,
        extrap_method=esmf_extrap_method,
        extrap_dist_exponent=extrap_dist_exponent,
        extrap_num_src_pnts=extrap_num_src_pnts,
        extrap_num_levels=extrap_num_levels,
        factors=filename is None,
    )
    if allow_masked_values:
        kwargs.update(dict(src_mask_values=[0], dst_mask_values=[0]))
    # Only add the vector_regrid argument if it is given and true; this supports backwards
    # compatibility with versions of ESMPy prior to 8.9.0 that do not have this option.
    # (If the user explicitly sets the vector_regrid argument, however, that will still be
    # passed through; this will lead to an exception with older ESMPy versions.)
    if vector_regrid:
        kwargs['vector_regrid'] = vector_regrid

    try:
        regrid = ESMF.Regrid(sourcefield, destfield, **kwargs)
    except ESMF.util.exceptions.PIOMissing as err:
        raise ValueError(
            'ESMF needs to be build with parallel-IO to be able to write weights to file. '
            'You can either write the weights using xESMF instead or re-install ESMF.'
        ) from err

    return regrid


def esmf_regrid_apply(regrid, indata):
    """
    Apply existing regridding weights to the data field,
    using ESMPy's built-in functionality.

    xESMF use Scipy to apply weights instead of this.
    This is only for benchmarking Scipy's result and performance.

    Parameters
    ----------
    regrid : ESMF.Regrid object
        Contains the mapping from the source grid to the destination grid.

        Users should create them by esmf_regrid_build(),
        instead of ESMPy's original API.

    indata : numpy array of shape ``(Nlon, Nlat, N1, N2, ...)``
        Extra dimensions ``(N1, N2, ...)`` are specified in
        ``esmf_regrid_build()``.

        Recommend Fortran-ordering to match ESMPy internal.

    Returns
    -------
    outdata : numpy array of shape ``(Nlon_out, Nlat_out, N1, N2, ...)``

    """

    # Passing C-ordered input data will be terribly slow,
    # since indata is often quite large and re-ordering memory is expensive.
    warn_f_contiguous(indata)

    # Get the pointers to source and destination fields.
    # Because the regrid object points to its underlying field&grid,
    # we can just pass regrid from ESMF_regrid_build() to ESMF_regrid_apply(),
    # without having to pass all the field&grid objects.
    sourcefield = regrid.srcfield
    destfield = regrid.dstfield

    # pass numpy array to the underlying Fortran array
    sourcefield.data[...] = indata

    # apply regridding weights
    destfield = regrid(sourcefield, destfield)

    return destfield.data


def esmf_regrid_finalize(regrid):
    """
    Free the underlying Fortran array to avoid memory leak.

    After calling ``destroy()`` on regrid or its fields, we cannot use the
    regrid method anymore, but the input and output data still exist.

    Parameters
    ----------
    regrid : ESMF.Regrid object

    """
    # We do not destroy the Grids here, as they might be reused between multiple regrids
    regrid.destroy()
    regrid.srcfield.destroy()
    regrid.dstfield.destroy()

    # double check
    assert regrid.finalized
    assert regrid.srcfield.finalized
    assert regrid.dstfield.finalized
