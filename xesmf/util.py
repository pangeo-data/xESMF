import warnings

import numpy as np
import xarray as xr
from cf_xarray import bounds_to_vertices

try:
    import esmpy as ESMF
except ImportError:
    import ESMF


LON_CF_ATTRS = {'standard_name': 'longitude', 'units': 'degrees_east'}
LAT_CF_ATTRS = {'standard_name': 'latitude', 'units': 'degrees_north'}


def warn_f_contiguous(a):
    """
    Give a warning if input array if not Fortran-ordered.

    ESMPy expects Fortran-ordered array. Passing C-ordered array will slow down
    performance due to memory rearrangement.

    Parameters
    ----------
    a : numpy array
    """
    if not a.flags['F_CONTIGUOUS']:
        warnings.warn('Input array is not F_CONTIGUOUS. ' 'Will affect performance.')


def warn_lat_range(lat):
    """
    Give a warning if latitude is outside of [-90, 90]

    Longitute, on the other hand, can be in any range,
    since the it the transform is done in (x, y, z) space.

    Parameters
    ----------
    lat : numpy array
    """
    if (lat.max() > 90.0) or (lat.min() < -90.0):
        warnings.warn('Latitude is outside of [-90, 90]')


def _get_lon_lat(ds):
    """Return lon and lat extracted from ds."""
    if ('lat' in ds and 'lon' in ds) or ('lat' in ds.coords and 'lon' in ds.coords):
        # Old way.
        return ds['lon'], ds['lat']
    # else : cf-xarray way
    try:
        lon = ds.cf['longitude']
        lat = ds.cf['latitude']
    except (KeyError, AttributeError, ValueError):
        # KeyError if cfxr doesn't detect the coords
        # AttributeError if ds is a dict
        raise ValueError('dataset must include lon/lat or be CF-compliant')

    return lon, lat


def _get_lon_lat_bounds(ds):
    """Return bounds of lon and lat extracted from ds."""
    if 'lat_b' in ds and 'lon_b' in ds:
        # Old way.
        return ds['lon_b'], ds['lat_b']
    # else : cf-xarray way
    if 'longitude' not in ds.cf.coordinates:
        # If we are here, _get_lon_lat() didn't fail, thus we should be able to guess the coords.
        ds = ds.cf.guess_coord_axis()
    try:
        lon_bnds = ds.cf.get_bounds('longitude')
        lat_bnds = ds.cf.get_bounds('latitude')
    except KeyError:  # bounds are not already present
        if ds.cf['longitude'].ndim > 1:
            # We cannot infer 2D bounds, raise KeyError as custom "lon_b" is missing.
            raise KeyError('lon_b')
        lon_name = ds.cf['longitude'].name
        lat_name = ds.cf['latitude'].name
        ds = ds.cf.add_bounds([lon_name, lat_name])
        lon_bnds = ds.cf.get_bounds('longitude')
        # Inferred bounds of cells centred on the poles extend past +/-90 degrees,
        # which corrupts the conservative weights of the polar cells. Clip them.
        lat_bnds = ds.cf.get_bounds('latitude').clip(-90, 90)

    # Convert from CF bounds to xESMF bounds.
    # order=None is because we don't want to assume the dimension order for 2D bounds.
    lon_b = bounds_to_vertices(lon_bnds, ds.cf.get_bounds_dim_name('longitude'), order=None)
    lat_b = bounds_to_vertices(lat_bnds, ds.cf.get_bounds_dim_name('latitude'), order=None)
    return lon_b, lat_b


def cell_area(ds, earth_radius=None):
    """
    Get cell area of a grid, assuming a sphere.

    Parameters
    ----------
    ds : xarray Dataset
        Input grid, longitude and latitude required.
        Curvilinear coordinate system also require cell bounds to be present.
    earth_radius : float, optional
        Earth radius, assuming a sphere, in km.

    Returns
    -------
    area : xarray DataArray
        Cell area. If the earth radius is given, units are km^2, otherwise they are steradian (sr).
    """
    from .core import Grid  # noqa

    grid, dim_names = Grid.from_xarray(ds, need_bounds=True)
    field = ESMF.Field(grid)
    field.get_area()  # compute area

    # F-ordering to C-ordering
    # copy the array to make sure it persists after ESMF object is freed
    area = field.data.T.copy()
    field.destroy()

    # Wrap in xarray
    area = xr.DataArray(
        area,
        dims=dim_names,
        attrs={
            'units': 'sr',
            'standard_name': 'cell_area',
            'long_name': 'Cell area, assuming a sphere.',
        },
    )
    # Fancy trick to get all related coordinates without needing to list them explicitly.
    # We add all and let xarray choose which one to keep when selecting the variable
    area = ds.coords.to_dataset().assign(area=area).area

    if earth_radius is not None:
        area = (area * earth_radius**2).assign_attrs(units='km2')
    return area


def _get_edge_indices_2d(nlons, nlats):
    """Get edge indices for a 2D nlats x nlons grid."""
    edge_mask = np.zeros((nlats, nlons), dtype=bool)
    edge_mask[:1, :] = True
    edge_mask[-1:, :] = True
    edge_mask[:, :1] = True
    edge_mask[:, -1:] = True
    return np.where(edge_mask.ravel())[0]


def _unname_dataset(ds, sequence, dims, suffix):
    """Rename everything in a dataset so that it can be aligned without modification with another."""
    if sequence:
        dim = list(set(dims) - {'dummy'})[0]
        ds = ds.rename({dim: f'x{suffix}'})
    else:
        ds = ds.rename({dims[0]: f'y{suffix}', dims[1]: f'x{suffix}'})
    if ds[f'x{suffix}'].attrs.get('bounds'):
        ds = ds.rename({ds[f'x{suffix}'].attrs['bounds']: f'x{suffix}_bounds'})
        ds[f'x{suffix}'].attrs['bounds'] = f'x{suffix}_bounds'
    if not sequence and ds[f'y{suffix}'].attrs.get('bounds'):
        ds = ds.rename({ds[f'y{suffix}'].attrs['bounds']: f'y{suffix}_bounds'})
        ds[f'y{suffix}'].attrs['bounds'] = f'y{suffix}_bounds'

    # If coords and dims are the same, renaming has already been done.
    ds = ds.rename(
        {
            coord: coord + suffix
            for coord in ds.coords.keys()
            if coord not in (f'y{suffix}', f'x{suffix}')
        }
    )
    return ds


def _rename_dataset(ds, sequence, dims, suffix):
    """Restore coordinate names from an "unnamed" dataset"""
    ds = ds.rename(
        {
            coord: coord.rstrip(suffix)
            for coord in ds.coords.keys()
            if coord not in dims
            and coord.endswith(suffix)
            and coord not in (f'y{suffix}', f'x{suffix}')
        }
    )
    if sequence:
        ds = ds.rename({f'x{suffix}': dims[0]})
    else:
        ds = ds.rename({f'y{suffix}': dims[0], f'x{suffix}': dims[1]})
    return ds


# Moved deprecated functions


def cf_grid_2d(*args, **kwargs):
    warnings.warn(
        '`cf_grid_2d` has been moved to `xesmf.testing` and will be removed from `util` in a future release. Please update your code.',
        FutureWarning,
    )
    from .testing import cf_grid_2d

    return cf_grid_2d(*args, **kwargs)


def grid_2d(*args, **kwargs):
    warnings.warn(
        '`grid_2d` has been moved to `xesmf.testing` and will be removed from `util` in a future release. Please update your code.',
        FutureWarning,
    )
    from .testing import grid_2d

    return grid_2d(*args, **kwargs)


def grid_global(*args, **kwargs):
    warnings.warn(
        '`grid_global` has been moved to `xesmf.testing` and will be removed from `util` in a future release. Please update your code.',
        FutureWarning,
    )
    from .testing import grid_global

    return grid_global(*args, **kwargs)
