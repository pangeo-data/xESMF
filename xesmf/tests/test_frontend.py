import inspect
import os
import warnings

import cf_xarray as cfxr
import dask
import numpy as np
import pytest
import sparse
import xarray as xr
from dask.array.core import PerformanceWarning
from esmpy import __version__ as esmf_version
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal, assert_equal
from packaging.version import Version
from shapely import segmentize
from shapely.geometry import MultiPolygon, Polygon

try:
    import esmpy as ESMF
except ImportError:
    import ESMF

import xesmf as xe
from xesmf.frontend import as_2d_mesh

dask_schedulers = ['threaded_scheduler', 'processes_scheduler', 'distributed_scheduler']
pytestmark = pytest.mark.filterwarnings('ignore:Input array is not C_CONTIGUOUS')

# same test data as test_backend.py, but here we can use xarray DataSet
ds_in = xe.util.grid_global(20, 12)
ds_in.lat.attrs['standard_name'] = 'latitude'
ds_in.lon.attrs['standard_name'] = 'longitude'
ds_out = xe.util.grid_global(15, 9)

horiz_shape_in = ds_in['lon'].shape
horiz_shape_out = ds_out['lon'].shape

ds_in['data'] = xe.data.wave_smooth(ds_in['lon'], ds_in['lat'])
ds_out['data_ref'] = xe.data.wave_smooth(ds_out['lon'], ds_out['lat'])

# 4D data to test broadcasting, increasing linearly with time and lev
ds_in.coords['time'] = np.arange(7) + 1
ds_in.coords['lev'] = np.arange(11) + 1
ds_in['data4D'] = ds_in['time'] * ds_in['lev'] * ds_in['data']
ds_in['data4D_f4'] = ds_in['data4D'].astype('f4')
ds_out['data4D_ref'] = ds_in['time'] * ds_in['lev'] * ds_out['data_ref']

# use non-divisible chunk size to catch edge cases
ds_in_chunked = ds_in.chunk({'time': 3, 'lev': 2})
ds_spatial_chunked = ds_in.chunk({'time': 3, 'lev': 2, 'y': 5, 'x': 9})
ds_out_chunked = ds_out.chunk({'y': 5, 'x': 5})

ds_locs = xr.Dataset()
ds_locs['lat'] = xr.DataArray(data=[-20, -10, 0, 10], dims=('locations',))
ds_locs['lon'] = xr.DataArray(data=[0, 5, 10, 15], dims=('locations',))
ds_locs_chunked = ds_locs.chunk(2)


# For polygon handling and spatial average
ds_savg = xr.Dataset(
    coords={
        'lat': (('lat',), [0.5, 1.5]),
        'lon': (('lon',), [0.5, 1.5, 2.5]),
        'lat_b': (('lat_b',), [0, 1, 2]),
        'lon_b': (('lon_b',), [0, 1, 2, 3]),
    },
    data_vars={'abc': (('lon', 'lat'), [[1.0, 2.0], [3.0, 4.0], [2.0, 4.0]])},
)
polys_raw = [
    Polygon([[0.5, 0.5], [0.5, 1.5], [1.5, 0.5]]),  # Simple triangle polygon
    MultiPolygon(
        [
            Polygon([[0.25, 1.25], [0.25, 1.75], [0.75, 1.75], [0.75, 1.25]]),
            Polygon([[1.25, 1.25], [1.25, 1.75], [1.75, 1.75], [1.75, 1.25]]),
        ]
    ),  # Multipolygon on 2 and 4
    Polygon(
        [[0, 0], [0, 1], [2, 1], [2, 0]],
        holes=[[[0.5, 0.25], [0.5, 0.75], [1.0, 0.75], [1.0, 0.25]]],
    ),  # Simple polygon covering 1 and 3 with hole over 1
    Polygon([[1, 1], [1, 3], [3, 3], [3, 1]]),  # Polygon partially outside, covering a part of 4
    Polygon([[3, 3], [3, 4], [4, 4], [4, 3]]),  # Polygon totally outside
    Polygon(
        [
            [0, 0],
            [0.5, 0.5],
            [0, 1],
            [0.5, 1.5],
            [0, 2],
            [2, 2],
            [1.5, 1.5],
            [2, 1],
            [1.5, 0.5],
            [2, 0],
        ]
    ),  # Long multifaceted polygon
    [
        Polygon([[0.5, 0.5], [0.5, 1.5], [1.5, 0.5]]),
        MultiPolygon(
            [
                Polygon([[0.25, 1.25], [0.25, 1.75], [0.75, 1.75], [0.75, 1.25]]),
                Polygon([[1, 1], [1, 2], [2, 2], [2, 1]]),
            ]
        ),
    ],  # Combination of Polygon and MultiPolygon with two different areas
]


# Create synthetic mesh for tests.
mesh_nx = 4
mesh_ny = 4
mesh_fill_value = -1

mesh_lon_vals = np.linspace(0.0, 3.0, mesh_nx, dtype=np.float64)
mesh_lat_vals = np.linspace(0.0, 3.0, mesh_ny, dtype=np.float64)
mesh_lon2d, mesh_lat2d = np.meshgrid(mesh_lon_vals, mesh_lat_vals, indexing='xy')

mesh_faces = []
for j in range(mesh_ny - 1):
    for i in range(mesh_nx - 1):
        n00 = j * mesh_nx + i
        n10 = n00 + 1
        n01 = (j + 1) * mesh_nx + i
        n11 = n01 + 1
        mesh_faces.extend([[n00, n10, n11], [n00, n11, n01]])

mesh_face_node_connectivity = np.full((len(mesh_faces), 4), mesh_fill_value, dtype=np.int64)
for k, face in enumerate(mesh_faces):
    mesh_face_node_connectivity[k, : len(face)] = face

ds_mesh = xr.Dataset(
    coords={
        'node_lon': ('n_node', mesh_lon2d.ravel()),
        'node_lat': ('n_node', mesh_lat2d.ravel()),
        'face_lon': (
            'n_face',
            np.asarray([mesh_lon2d.ravel()[face].mean() for face in mesh_faces], dtype=np.float64),
        ),
        'face_lat': (
            'n_face',
            np.asarray([mesh_lat2d.ravel()[face].mean() for face in mesh_faces], dtype=np.float64),
        ),
    },
    data_vars={
        'face_node_connectivity': (
            ('n_face', 'n_max_face_nodes'),
            mesh_face_node_connectivity,
            {'_FillValue': mesh_fill_value},
        ),
    },
)

ds_mesh['data'] = (
    'n_face',
    xe.data.wave_smooth(ds_mesh['face_lon'], ds_mesh['face_lat']).data,
)
ds_mesh['data'].attrs.update(
    location='face',
    mesh='mesh',
)

# synthetic node data
ds_mesh['node_data'] = (
    'n_node',
    xe.data.wave_smooth(ds_mesh['node_lon'], ds_mesh['node_lat']).data,
)
# to check auto mesh detection
ds_mesh['node_data'].attrs.update(
    location='node',
    mesh='mesh',
)

# mesh with xyz for tests;
mesh_node_lon_rad = np.radians(ds_mesh['node_lon'].values)
mesh_node_lat_rad = np.radians(ds_mesh['node_lat'].values)

mesh_face_lon_rad = np.radians(ds_mesh['face_lon'].values)
mesh_face_lat_rad = np.radians(ds_mesh['face_lat'].values)

ds_mesh_xyz = xr.Dataset(
    coords={
        'node_x': ('n_node', np.cos(mesh_node_lat_rad) * np.cos(mesh_node_lon_rad)),
        'node_y': ('n_node', np.cos(mesh_node_lat_rad) * np.sin(mesh_node_lon_rad)),
        'node_z': ('n_node', np.sin(mesh_node_lat_rad)),
        'face_x': ('n_face', np.cos(mesh_face_lat_rad) * np.cos(mesh_face_lon_rad)),
        'face_y': ('n_face', np.cos(mesh_face_lat_rad) * np.sin(mesh_face_lon_rad)),
        'face_z': ('n_face', np.sin(mesh_face_lat_rad)),
    },
    data_vars={
        'face_node_connectivity': (
            ('n_face', 'n_max_face_nodes'),
            ds_mesh['face_node_connectivity'].data.copy(),
            ds_mesh['face_node_connectivity'].attrs.copy(),
        ),
        'data': (
            'n_face',
            ds_mesh['data'].data.copy(),
        ),
    },
)


def _segmentize(p):
    if isinstance(p, list):
        return list(map(_segmentize, p))
    return segmentize(p, 0.99)


polys = list(map(_segmentize, polys_raw))
exps_polys = [1.75, 3, 2.1429, 4, 0, 2.5, [1.75, 3.6]]


def test_as_2d_mesh():
    # 2D grid should not change
    lon2d = ds_in['lon'].values
    lat2d = ds_in['lat'].values
    assert_equal((lon2d, lat2d), as_2d_mesh(lon2d, lat2d))

    # 1D grid should become 2D
    lon1d = lon2d[0, :]
    lat1d = lat2d[:, 0]
    assert_equal((lon2d, lat2d), as_2d_mesh(lon1d, lat1d))

    # mix of 1D and 2D should fail
    with pytest.raises(ValueError):
        as_2d_mesh(lon1d, lat2d)


# 'patch' is too slow to test
methods_list = ['bilinear', 'conservative', 'nearest_s2d', 'nearest_d2s']


def _smooth_integral_field(grid):
    lon = np.deg2rad(grid['lon'])
    lat = np.deg2rad(grid['lat'])
    return 2 + np.exp(0.45 * np.sin(lon) + 0.25 * np.cos(2 * lon + lat) + 0.35 * np.sin(lat))


def _area_integral(grid, field):
    return float((field * xe.util.cell_area(grid)).sum())


def _relative_integral_error(grid_in, field_in, grid_out, field_out):
    return abs(_area_integral(grid_out, field_out) - _area_integral(grid_in, field_in)) / abs(
        _area_integral(grid_in, field_in)
    )


def _rmse(actual, expected):
    return float(np.sqrt(((actual - expected) ** 2).mean()))


@pytest.mark.parametrize(
    'locstream_in,locstream_out,method,unmapped_to_nan',
    [
        (False, False, 'conservative', False),
        (False, False, 'bilinear', False),
        (False, True, 'bilinear', False),
        (False, False, 'nearest_s2d', False),
        (False, True, 'nearest_s2d', False),
        (True, False, 'nearest_s2d', False),
        (True, True, 'nearest_s2d', False),
        (False, False, 'nearest_d2s', False),
        (False, True, 'nearest_d2s', False),
        (True, False, 'nearest_d2s', False),
        (True, True, 'nearest_d2s', False),
        (False, False, 'conservative', True),
        (False, False, 'bilinear', True),
        (False, True, 'bilinear', True),
        (False, False, 'nearest_s2d', True),
        (False, True, 'nearest_s2d', True),
        (True, False, 'nearest_s2d', True),
        (True, True, 'nearest_s2d', True),
        (False, False, 'nearest_d2s', True),
        (False, True, 'nearest_d2s', True),
        (True, False, 'nearest_d2s', True),
        (True, True, 'nearest_d2s', True),
    ],
)
def test_build_regridder(method, locstream_in, locstream_out, unmapped_to_nan):
    din = ds_locs if locstream_in else ds_in
    dout = ds_locs if locstream_out else ds_out

    regridder = xe.Regridder(
        din, dout, method, locstream_in=locstream_in, locstream_out=locstream_out
    )

    # check screen output
    assert repr(regridder) == str(regridder)
    assert 'xESMF Regridder' in str(regridder)
    assert method in str(regridder)


def test_regridder_positional_arguments_backward_compatible():
    bound = inspect.signature(xe.Regridder).bind(
        ds_in,
        ds_out,
        'bilinear',
        False,  # locstream_in
        False,  # locstream_out
        True,  # periodic
        False,  # parallel
    )
    bound.apply_defaults()

    assert bound.arguments['periodic'] is True
    assert bound.arguments['parallel'] is False
    assert bound.arguments['mesh_in'] is False
    assert bound.arguments['mesh_out'] is False
    assert bound.arguments['mesh_location'] == 'auto'


def test_regridder_creep_fill_validation():
    with pytest.raises(ValueError, match='extrap_num_levels'):
        xe.Regridder(
            ds_in,
            ds_out,
            'bilinear',
            extrap_method='creep_fill',
        )

    with pytest.raises(ValueError, match='not supported with conservative'):
        xe.Regridder(
            ds_in,
            ds_out,
            'conservative',
            extrap_method='creep_fill',
            extrap_num_levels=4,
        )

    with pytest.raises(ValueError, match='not supported with conservative'):
        xe.Regridder(
            ds_in,
            ds_out,
            'conservative_2nd',
            extrap_method='creep_fill',
            extrap_num_levels=4,
        )


def test_existing_weights():
    # the first run
    method = 'bilinear'
    regridder = xe.Regridder(ds_in, ds_out, method)
    fn = regridder.to_netcdf()

    # make sure we can reuse weights
    assert os.path.exists(fn)
    regridder_reuse = xe.Regridder(ds_in, ds_out, method, weights=fn)
    assert regridder_reuse.weights.shape == regridder.weights.shape

    # this should also work with reuse_weights=True
    regridder_reuse = xe.Regridder(ds_in, ds_out, method, reuse_weights=True, weights=fn)
    assert regridder_reuse.weights.shape == regridder.weights.shape

    # or can also overwrite it
    xe.Regridder(ds_in, ds_out, method)

    # check legacy args still work
    regridder = xe.Regridder(ds_in, ds_out, method, filename='wgts.nc')
    regridder_reuse = xe.Regridder(ds_in, ds_out, method, reuse_weights=True, filename='wgts.nc')
    assert regridder_reuse.weights.shape == regridder.weights.shape

    # check fails on non-existent file
    with pytest.raises(OSError):
        xe.Regridder(ds_in, ds_out, method, reuse_weights=True, filename='fakewgts.nc')

    # check fails if no weights are provided
    with pytest.raises(ValueError):
        xe.Regridder(ds_in, ds_out, method, reuse_weights=True)


def test_regridder_w():
    """Check that the `w` property for dimensioned weights works."""
    regridder = xe.Regridder(ds_in, ds_out, method='bilinear')
    w = regridder.w
    assert w.shape == ds_out.lon.shape + ds_in.lon.shape

    p = segmentize(Polygon([(-10, -10), (10, -10), (10, 10), (-10, 10)]), 1)

    averager = xe.SpatialAverager(ds_in, [p])
    assert averager.w.shape == (1,) + ds_in.lon.shape

    ds_in_cf = xe.util.grid_global(15, 15, cf=True)
    ds_out_cf = xe.util.grid_global(30, 30, cf=True)

    regridder_cf = xe.Regridder(ds_in_cf, ds_out_cf, method='bilinear')
    w_cf = regridder_cf.w
    assert w_cf.shape == (
        ds_out_cf.lat.shape + ds_out_cf.lon.shape + ds_in_cf.lat.shape + ds_in_cf.lon.shape
    )

    averager = xe.SpatialAverager(ds_in_cf, [p, p])
    assert averager.w.shape == (2,) + ds_in_cf.lat.shape + ds_in_cf.lon.shape


@pytest.mark.skipif(not ESMF.api.constants._ESMF_PIO, reason='ESMF without parallel I/O')
@pytest.mark.parametrize('unmapped_to_nan', [True, False])
def test_to_netcdf(tmp_path, unmapped_to_nan):
    from xesmf.backend import Grid, esmf_regrid_build

    # Let the frontend write the weights to disk
    xfn = tmp_path / 'ESMF_weights.nc'
    method = 'bilinear'
    regridder = xe.Regridder(ds_in, ds_out, method, unmapped_to_nan=unmapped_to_nan)
    regridder.to_netcdf(filename=xfn)

    grid_in = Grid.from_xarray(ds_in['lon'].values.T, ds_in['lat'].values.T)
    grid_out = Grid.from_xarray(ds_out['lon'].values.T, ds_out['lat'].values.T)

    # Let the ESMPy backend write the weights to disk
    efn = tmp_path / 'weights.nc'
    esmf_regrid_build(grid_in, grid_out, method=method, filename=str(efn))

    x = xr.open_dataset(xfn)
    # Our title has " - Generated by xESMF" appended, so not comparable
    # This also minimally tests the presence of the attributes
    del x.attrs['title']
    del x.attrs['xesmf_version']
    e = xr.open_dataset(efn)
    e.attrs.pop('title', None)

    # ESMF added attributes in 8.9.1
    if Version(esmf_version) < Version('8.9.1'):
        x = x.drop_attrs()
        e = e.drop_attrs()

    if unmapped_to_nan:
        # Reformat to sparse COO matrix
        smat = xe.smm.read_weights(e, np.prod(ds_in['lon'].shape), np.prod(ds_out['lon'].shape))
        # Add NaNs to weights
        smat = xe.smm.add_nans_to_weights(smat)
        # Updating the dataset
        e = xr.Dataset(
            {
                'S': (['n_s'], smat.data.data),
                'row': (['n_s'], smat.data.coords[0, :] + 1),
                'col': (['n_s'], smat.data.coords[1, :] + 1),
            },
            attrs=e.attrs,
        )

    xr.testing.assert_identical(x, e)


@pytest.mark.parametrize('method', ['conservative', 'conservative_2nd'])
def test_conservative_without_bounds(method):
    with pytest.raises(KeyError):
        xe.Regridder(ds_in.drop_vars('lon_b'), ds_out, method)


def test_conservative_2nd_regridder_builds_and_reuses_weights(tmp_path):
    regridder = xe.Regridder(ds_in, ds_out, 'conservative_2nd')
    dr_out = regridder(ds_in['data'])

    assert dr_out.shape == horiz_shape_out
    assert regridder.weights.data.nnz > 0

    filename = tmp_path / 'conservative_2nd_weights.nc'
    regridder.to_netcdf(filename=filename)
    regridder_reuse = xe.Regridder(
        ds_in, ds_out, 'conservative_2nd', reuse_weights=True, filename=filename
    )

    assert regridder_reuse.weights.shape == regridder.weights.shape


def test_conservative_2nd_preserves_area_weighted_integral_unlike_smooth_interpolation():
    grid_in = xe.util.grid_global(20, 15)
    grid_out = xe.util.grid_global(4, 4)
    field_in = _smooth_integral_field(grid_in)

    regridder = xe.Regridder(grid_in, grid_out, 'conservative_2nd')
    field_out = regridder(field_in)

    assert _relative_integral_error(grid_in, field_in, grid_out, field_out) < 1e-12

    for method in ['bilinear', 'patch']:
        smooth_interpolated = xe.Regridder(grid_in, grid_out, method, periodic=True)(field_in)
        assert _relative_integral_error(grid_in, field_in, grid_out, smooth_interpolated) > 1e-6


def test_conservative_2nd_has_lower_smooth_field_rmse_than_first_order():
    grid_coarse = xe.util.grid_global(20, 15)
    grid_fine = xe.util.grid_global(4, 4)
    field_coarse = _smooth_integral_field(grid_coarse)
    field_fine_ref = _smooth_integral_field(grid_fine)

    first_order = xe.Regridder(grid_coarse, grid_fine, 'conservative')(field_coarse)
    second_order = xe.Regridder(grid_coarse, grid_fine, 'conservative_2nd')(field_coarse)

    # CONSERVE_2ND may overshoot source bounds, so compare accuracy rather than extrema.
    assert _rmse(second_order, field_fine_ref) < _rmse(first_order, field_fine_ref)


def test_regridder_from_dict():
    lon_in = ds_in['lon'].values
    lat_in = ds_in['lat'].values
    lon_out = ds_out['lon'].values
    lat_out = ds_out['lat'].values
    reg = xe.Regridder({'lon': lon_in, 'lat': lat_in}, {'lon': lon_out, 'lat': lat_out}, 'bilinear')
    with pytest.warns(UserWarning, match=r"Using dimensions \('y', 'x'\) from data variable"):
        reg(ds_in['data'])


def test_regrid_periodic_wrong():
    # not using periodic option
    with pytest.warns(UserWarning, match='covers all longitudes but periodic=False'):
        regridder = xe.Regridder(ds_in, ds_out, 'bilinear', unmapped_to_nan=False)

    dr_out = regridder(ds_in['data'])  # xarray DataArray

    # compare with analytical solution
    rel_err = (ds_out['data_ref'] - dr_out) / ds_out['data_ref']
    assert np.max(np.abs(rel_err)) == 1.0  # some data will be missing


def test_regrid_periodic_correct():
    regridder = xe.Regridder(ds_in, ds_out, 'bilinear', periodic=True)

    dr_out = regridder(ds_in['data'])

    # compare with analytical solution
    rel_err = (ds_out['data_ref'] - dr_out) / ds_out['data_ref']
    assert np.max(np.abs(rel_err)) < 0.065


def _global_1d(res, seam_duplicated=False):
    lon = np.arange(0, 360 + (res if seam_duplicated else 0) - 1e-9, res)
    lat = np.arange(-90 + res / 2, 90, res)
    return xr.Dataset(coords={'lon': ('lon', lon), 'lat': ('lat', lat)})


def _sphere_field(ds):
    la, lo = np.radians(ds.lat), np.radians(ds.lon)
    return (np.cos(la) * np.cos(lo) + np.sin(la)).transpose('lat', 'lon')


@pytest.mark.parametrize('method', ['bilinear', 'patch'])
def test_global_grid_polar_values(method):
    # GH422: fine target points poleward of the outermost source latitude were set to 0
    src, dst = _global_1d(4), _global_1d(1)
    polar = np.abs(dst.lat) > 88
    seam = dst.lon > src.lon.max()  # between the last and first source longitude
    interior = (np.abs(dst.lat) < 80) & ~seam
    with pytest.warns(UserWarning, match='covers all longitudes but periodic=False'):
        reg = xe.Regridder(src, dst, method)
    out = reg(_sphere_field(src))
    assert ((out == 0) & polar).sum() > 0  # unmapped, filled with 0
    assert ((out == 0) & seam).sum() > 0
    assert (np.abs(out - _sphere_field(dst)) > 0.9).where(polar, False).any()

    # the same points are NaN with unmapped_to_nan=True, the rest unchanged
    with pytest.warns(UserWarning, match='covers all longitudes but periodic=False'):
        reg_nan = xe.Regridder(src, dst, method, unmapped_to_nan=True)
    out_nan = reg_nan(_sphere_field(src))
    unmapped = out_nan.isnull()
    assert (unmapped & polar).sum() > 0
    assert not (unmapped & interior).any()
    assert (out.where(unmapped, 0) == 0).all()  # every NaN point was a 0 before
    xr.testing.assert_allclose(out.where(~unmapped), out_nan.where(~unmapped))

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        reg = xe.Regridder(src, dst, method, periodic=True)
    out = reg(_sphere_field(src))
    assert not out.isnull().any()
    assert np.abs(out - _sphere_field(dst)).max() < 0.01


def test_global_grid_duplicated_seam():
    src, dst = _global_1d(4, seam_duplicated=True), _global_1d(1)
    with pytest.raises(ValueError, match='same meridian'):
        xe.Regridder(src, dst, 'bilinear', periodic=True)
    with pytest.warns(UserWarning, match='same meridian'):
        xe.Regridder(src, dst, 'bilinear')


@pytest.mark.parametrize('method', ['bilinear', 'conservative', 'nearest_s2d'])
def test_no_periodic_warning(method):
    regional = xe.util.grid_2d(-20, 40, 2, 30, 60, 2)
    target = xe.util.grid_2d(-10, 30, 1, 35, 55, 1)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        xe.Regridder(regional, target, method)
    if method != 'bilinear':
        # conservative forces periodic=False, nearest_s2d maps every point
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            xe.Regridder(ds_in, ds_out, method)


def ds_2d_to_1d(ds):
    ds_temp = ds.reset_coords()
    ds_1d = xr.merge([ds_temp['lon'][0, :], ds_temp['lat'][:, 0]])
    ds_1d.coords['lon'] = ds_1d['lon']
    ds_1d.coords['lat'] = ds_1d['lat']
    return ds_1d


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize(
    'data_in',
    [
        pytest.param(np.array(ds_in['data']), id='np.ndarray'),
        pytest.param(ds_in['data'].copy(), id='xr.DataArray input'),
        pytest.param(ds_in[['data']].copy(), id='xr.Dataset input'),
        pytest.param(ds_in['data'].chunk(), id='da.Array input'),
    ],
)
def test_regridded_respects_input_dtype(dtype, data_in):
    """Tests regridded output has same dtype as input"""
    data_in = data_in.astype(dtype)
    regridder = xe.Regridder(ds_in, ds_out, 'bilinear')  # Make this a fixture?
    out = regridder(data_in)

    if isinstance(data_in, xr.Dataset):
        # When data_in is xr.Dataset, a mapping...
        assert out['data'].dtype == data_in['data'].dtype
    else:
        assert out.dtype == data_in.dtype


def test_regrid_with_1d_grid():
    ds_in_1d = ds_2d_to_1d(ds_in)
    ds_out_1d = ds_2d_to_1d(ds_out)

    regridder = xe.Regridder(ds_in_1d, ds_out_1d, 'bilinear', periodic=True)

    dr_out = regridder(ds_in['data'])

    # compare with analytical solution
    rel_err = (ds_out['data_ref'] - dr_out) / ds_out['data_ref']
    assert np.max(np.abs(rel_err)) < 0.065

    # metadata should be 1D
    assert_equal(dr_out['lon'].values, ds_out_1d['lon'].values)
    assert_equal(dr_out['lat'].values, ds_out_1d['lat'].values)


def test_regrid_with_1d_grid_infer_bounds():
    ds_in_1d = ds_2d_to_1d(ds_in).swap_dims(x='lon', y='lat')
    ds_out_1d = ds_2d_to_1d(ds_out).swap_dims(x='lon', y='lat')

    regridder = xe.Regridder(ds_in_1d, ds_out_1d, 'conservative', periodic=True)
    with pytest.warns(UserWarning, match=r"Using dimensions \('y', 'x'\) from data variable"):
        dr_out = regridder(ds_in['data'])

    # compare with provided-bounds solution
    dr_exp = xe.Regridder(ds_in, ds_out, 'conservative', periodic=True)(ds_in['data'])

    assert_allclose(dr_out, dr_exp)


@pytest.mark.parametrize('res', [0.25, 2.5])
def test_conservative_infer_bounds_pole_centred_grid(res):
    # Grids with points on the poles (e.g. ERA5, NCEP): inferred latitude bounds
    # must not extend past +/-90, or the polar rows get wrong weights.
    lat = np.arange(90, -90 - res / 2, -res)
    lon = np.arange(0, 360, res)
    ds = xr.Dataset(
        {'data': (('lat', 'lon'), np.full((lat.size, lon.size), 280.0))},
        coords={
            'lat': ('lat', lat, {'standard_name': 'latitude', 'units': 'degrees_north'}),
            'lon': ('lon', lon, {'standard_name': 'longitude', 'units': 'degrees_east'}),
        },
    )
    ds_out = xe.util.grid_global(1, 1, cf=True)
    out = xe.Regridder(ds, ds_out, 'conservative', periodic=True)(ds['data'])
    assert_allclose(out, 280.0, rtol=1e-6)


def test_regrid_cfbounds():
    # Test regridding when bounds are given in cf format with a custom "bounds" name.
    ds = ds_in.copy().drop_vars(['lat_b', 'lon_b'])
    ds['lon_bounds'] = cfxr.vertices_to_bounds(ds_in.lon_b, ('bnds', 'y', 'x'))
    ds['lat_bounds'] = cfxr.vertices_to_bounds(ds_in.lat_b, ('bnds', 'y', 'x'))
    ds.lat.attrs['bounds'] = 'lat_bounds'
    ds.lon.attrs['bounds'] = 'lon_bounds'

    regridder = xe.Regridder(ds, ds_out, 'conservative', periodic=True)
    dr_out = regridder(ds['data'])
    # compare with provided-bounds solution
    dr_exp = xe.Regridder(ds_in, ds_out, 'conservative', periodic=True)(ds_in['data'])
    assert_allclose(dr_out, dr_exp)


# TODO: consolidate (regrid method, input data types) combination
# using pytest fixtures and parameterization


@pytest.mark.parametrize('use_cfxr', [True, False])
def test_regrid_dataarray(use_cfxr):
    # xarray.DataArray containing in-memory numpy array
    if use_cfxr:
        ds_in2 = ds_in.rename(lat='latitude', lon='longitude')
        ds_out2 = ds_out.rename(lat='latitude', lon='longitude')
    else:
        ds_in2 = ds_in
        ds_out2 = ds_out

    regridder = xe.Regridder(ds_in2, ds_out2, 'conservative')

    outdata = regridder(ds_in2['data'].values)  # pure numpy array
    dr_out = regridder(ds_in2['data'])  # xarray DataArray

    # DataArray and numpy array should lead to the same result
    assert_equal(outdata, dr_out.values)

    # compare with analytical solution
    rel_err = (ds_out2['data_ref'] - dr_out) / ds_out2['data_ref']
    assert np.max(np.abs(rel_err)) < 0.05

    # check metadata
    lat_name = 'latitude' if use_cfxr else 'lat'
    lon_name = 'longitude' if use_cfxr else 'lon'
    xr.testing.assert_identical(dr_out[lat_name], ds_out2[lat_name])
    xr.testing.assert_identical(dr_out[lon_name], ds_out2[lon_name])

    # test broadcasting
    dr_out_4D = regridder(ds_in2['data4D'])

    # data over broadcasting dimensions should agree
    assert_almost_equal(
        ds_in2['data4D'].values.mean(axis=(2, 3)),
        dr_out_4D.values.mean(axis=(2, 3)),
        decimal=10,
    )

    # check metadata
    xr.testing.assert_identical(dr_out_4D['time'], ds_in2['time'])
    xr.testing.assert_identical(dr_out_4D['lev'], ds_in2['lev'])

    # test transposed
    dr_out_4D_t = regridder(ds_in2['data4D'].transpose(..., 'time', 'lev'))
    xr.testing.assert_identical(dr_out_4D, dr_out_4D_t)

    # test renamed dim
    if not use_cfxr:
        with pytest.warns(UserWarning, match=r"Using dimensions \('why', 'x'\)"):
            dr_out_rn = regridder(ds_in2.rename(y='why')['data'])
        xr.testing.assert_identical(dr_out, dr_out_rn)


@pytest.mark.parametrize('use_dask', [True, False])
def test_regrid_dataarray_endianess(use_dask):
    # xarray.DataArray containing in-memory numpy array
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')

    exp = regridder(ds_in['data'])  # Normal (little-endian)

    if use_dask:
        indata = ds_in.data.astype('>f8').chunk()
    else:
        indata = ds_in.data.astype('>f8')

    with pytest.warns(UserWarning, match='Input array has a dtype not supported'):
        out = regridder(indata)  # big endian

    # Results should be the same
    assert_equal(exp.values, out.values)
    assert out.dtype == '>f8'


def test_regrid_from_dataarray():
    # Check that creating Regridder from DataArrays doesn't fail
    xe.Regridder(ds_in['data'], ds_out['data_ref'], 'bilinear')


def test_regrid_dataarray_to_locstream():
    # xarray.DataArray containing in-memory numpy array

    regridder = xe.Regridder(ds_in, ds_locs, 'bilinear', locstream_out=True)

    outdata = regridder(ds_in['data'].values)  # pure numpy array
    dr_out = regridder(ds_in['data'])  # xarray DataArray
    dr_out_t = regridder(ds_in['data'].transpose())  # Transpose to test name matching

    # DataArray and numpy array should lead to the same result
    assert_equal(outdata.squeeze(), dr_out.values)
    assert_equal(outdata.squeeze(), dr_out_t.values)

    with pytest.raises(ValueError):
        regridder = xe.Regridder(ds_in, ds_locs, 'conservative', locstream_out=True)


def test_regrid_dataarray_from_locstream():
    # xarray.DataArray containing in-memory numpy array

    regridder = xe.Regridder(ds_locs, ds_in, 'nearest_s2d', locstream_in=True)

    outdata = regridder(ds_locs['lat'].values)  # pure numpy array
    dr_out = regridder(ds_locs['lat'])  # xarray DataArray
    # New dim and transpose to test name-matching
    dr_out_2D = regridder(ds_locs['lat'].expand_dims(other=[1]).transpose('locations', 'other'))

    # DataArray and numpy array should lead to the same result
    assert_equal(outdata, dr_out.values)
    assert_equal(outdata, dr_out_2D.sel(other=1).values)

    with pytest.raises(ValueError):
        regridder = xe.Regridder(ds_locs, ds_in, 'bilinear', locstream_in=True)
    with pytest.raises(ValueError):
        regridder = xe.Regridder(ds_locs, ds_in, 'patch', locstream_in=True)
    with pytest.raises(ValueError):
        regridder = xe.Regridder(ds_locs, ds_in, 'conservative', locstream_in=True)


def test_regrid_dataarray_from_mesh():
    ds_grid = xr.Dataset(
        coords={
            'lon': ds_out['lon'],
            'lat': ds_out['lat'],
        }
    )

    regridder = xe.Regridder(ds_mesh, ds_grid, 'bilinear', mesh_in=True, mesh_location='face')
    out = regridder(ds_mesh['data'])

    assert out.dims == ds_grid['lon'].dims
    assert out.shape == ds_grid['lon'].shape
    assert np.isfinite(out.values).any()


def test_regrid_dataarray_from_node_mesh():
    ds_grid = xr.Dataset(
        coords={
            'lon': ds_out['lon'],
            'lat': ds_out['lat'],
        }
    )

    regridder = xe.Regridder(
        ds_mesh,
        ds_grid,
        'bilinear',
        mesh_in=True,
        mesh_location='node',
    )
    out = regridder(ds_mesh['node_data'])

    assert regridder.shape_in == (1, ds_mesh.sizes['n_node'])
    assert regridder.n_in == ds_mesh.sizes['n_node']
    assert out.dims == ds_grid['lon'].dims
    assert out.shape == ds_grid['lon'].shape
    assert np.isfinite(out.values).any()


def test_regrid_dataarray_from_node_mesh_auto_location():
    ds_grid = xr.Dataset(
        coords={
            'lon': ds_out['lon'],
            'lat': ds_out['lat'],
        }
    )
    ds_node = ds_mesh.drop_vars('data')

    regridder = xe.Regridder(
        ds_node,
        ds_grid,
        'bilinear',
        mesh_in=True,
        # mesh_location='auto', Intentionally removed to test the default (auto)
    )
    out = regridder(ds_node['node_data'])

    assert regridder.shape_in == (1, ds_node.sizes['n_node'])
    assert out.shape == ds_grid['lon'].shape


@pytest.mark.parametrize('scheduler', dask_schedulers)
def test_regrid_dask(request, scheduler):
    # chunked dask array (no xarray metadata)
    scheduler = request.getfixturevalue(scheduler)
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')

    indata = ds_in_chunked['data'].data
    outdata = regridder(indata)

    assert dask.is_dask_collection(outdata)

    # lazy dask arrays have incorrect shape attribute due to last chunk
    assert outdata.shape == indata.shape[:-2] + horiz_shape_out

    # Check that the number of tasks is as predicted
    # ds_in has 1 chunk
    # thus output also has 1 chunk (output is not chunked if input isn't)
    # regridding adds 3 tasks, wrapping the weights adds 2
    n_task_out = len(outdata.__dask_graph__().keys())
    n_task_in = len(indata.__dask_graph__().keys())
    assert n_task_out == n_task_in + 5

    # Use very small chunks
    indata_chunked = indata.rechunk((5, 6))  # Now has 9 chunks (5, 6)
    with pytest.warns(
        PerformanceWarning,
        match=r'Regridding is increasing the number of chunks by a factor of 16.0',
    ):
        outdata = regridder(indata_chunked)
    # This is the case where we preserve chunk size
    assert outdata.chunksize == indata_chunked.chunksize
    n_task_out = len(outdata.__dask_graph__().keys())
    n_task_in = len(indata_chunked.__dask_graph__().keys())
    # input has 9 chunks
    # output has 16
    # Regridding adds 2 * 9 * 16 + 16 + 64 (I'm not sure I fully understand how dasks sums at the end)
    # Wrapping the weights adds 9 * 16 + 1
    assert n_task_out == n_task_in + 513

    # Prescribe chunks
    outdata = regridder(indata, output_chunks=(-1, 12))
    n_task_out = len(outdata.__dask_graph__().keys())
    n_task_in = len(indata.__dask_graph__().keys())
    # input has 1 chunks
    # output has 2
    # Regridding adds 2 * 1 * 2 + 2
    # Wrapping the weights adds 1 * 2 + 1
    assert n_task_out == n_task_in + 9

    outdata_ref = ds_out['data_ref'].values
    rel_err = (outdata.compute() - outdata_ref) / outdata_ref
    assert np.max(np.abs(rel_err)) < 0.05


@pytest.mark.parametrize('scheduler', dask_schedulers)
def test_regrid_dask_to_locstream(request, scheduler):
    # chunked dask array (no xarray metadata)

    scheduler = request.getfixturevalue(scheduler)
    regridder = xe.Regridder(ds_in, ds_locs, 'bilinear', locstream_out=True)

    indata = ds_in_chunked['data4D'].data
    outdata = regridder(indata)
    assert dask.is_dask_collection(outdata)


@pytest.mark.parametrize('scheduler', dask_schedulers)
def test_regrid_dask_from_locstream(request, scheduler):
    # chunked dask array (no xarray metadata)

    scheduler = request.getfixturevalue(scheduler)
    regridder = xe.Regridder(ds_locs, ds_in, 'nearest_s2d', locstream_in=True)

    outdata = regridder(ds_locs.chunk()['lat'].data)
    assert dask.is_dask_collection(outdata)


@pytest.mark.parametrize('scheduler', dask_schedulers)
def test_regrid_dataarray_dask(request, scheduler):
    # xarray.DataArray containing chunked dask array
    scheduler = request.getfixturevalue(scheduler)
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')

    dr_in = ds_in_chunked['data4D']
    dr_out = regridder(dr_in)
    assert dask.is_dask_collection(dr_out)

    assert dr_out.data.shape == dr_in.data.shape[:-2] + horiz_shape_out

    # data over broadcasting dimensions should agree
    assert_almost_equal(dr_in.values.mean(axis=(2, 3)), dr_out.values.mean(axis=(2, 3)), decimal=10)

    # check metadata
    xr.testing.assert_identical(dr_out['time'], dr_in['time'])
    xr.testing.assert_identical(dr_out['lev'], dr_in['lev'])
    assert_equal(dr_out['lat'].values, ds_out['lat'].values)
    assert_equal(dr_out['lon'].values, ds_out['lon'].values)


@pytest.mark.parametrize('scheduler', dask_schedulers)
def test_regrid_dataarray_dask_to_locstream(request, scheduler):
    # xarray.DataArray containing chunked dask array
    scheduler = request.getfixturevalue(scheduler)
    regridder = xe.Regridder(ds_in, ds_locs, 'bilinear', locstream_out=True)

    dr_in = ds_in_chunked['data4D']
    dr_out = regridder(dr_in)
    assert dask.is_dask_collection(dr_out)


@pytest.mark.parametrize('scheduler', dask_schedulers)
def test_regrid_dataarray_dask_from_locstream(request, scheduler):
    # xarray.DataArray containing chunked dask array

    scheduler = request.getfixturevalue(scheduler)
    regridder = xe.Regridder(ds_locs, ds_in, 'nearest_s2d', locstream_in=True)

    outdata = regridder(ds_locs.chunk()['lat'])
    assert dask.is_dask_collection(outdata)


def test_dask_output_chunks():
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')

    test_output_chunks_tuple = (10, 12)
    test_output_chunks_dict = {'y': 10, 'x': 12}
    indata = ds_spatial_chunked['data4D'].data  # Data chunked along spatial dims
    # Use ridiculous small chunk size value to be sure it _isn't_ impacting computation.
    with dask.config.set({'array.chunk-size': '1MiB'}), pytest.warns(PerformanceWarning):
        outdata = regridder(indata)
        outdata_spec_tuple = regridder(indata, output_chunks=test_output_chunks_tuple)
        outdata_spec_dict = regridder(indata, output_chunks=test_output_chunks_dict)

    assert dask.is_dask_collection(outdata)
    assert dask.is_dask_collection(outdata_spec_tuple)
    assert dask.is_dask_collection(outdata_spec_dict)

    # Verify that the default chunking is correct
    assert outdata.shape == indata.shape[:-2] + horiz_shape_out
    assert outdata.chunksize == indata.chunksize

    # Verify that we get specified outputchunks when the argument is provided
    assert outdata_spec_tuple.shape == indata.shape[:-2] + horiz_shape_out
    assert outdata_spec_tuple.chunksize == indata.chunksize[:-2] + test_output_chunks_tuple

    assert outdata_spec_dict.shape == indata.shape[:-2] + horiz_shape_out
    assert (
        outdata_spec_dict.chunksize == indata.chunksize[:-2] + test_output_chunks_tuple
    )  # dict should've been converted to tuple


def test_para_weight_gen():
    # Generating weights in serial and parallel
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')
    para_regridder = xe.Regridder(ds_in, ds_out_chunked, 'conservative', parallel=True)

    # weights should be identical between serial and parallel
    assert all(regridder.w.data.data == para_regridder.w.data.data)

    # Should work with a rectilinear version too (where dims == coords)
    ds_in_cf = xe.util.cf_grid_2d(-90, 90, 20, -45, 45, 12)
    ds_out_cf = xe.util.cf_grid_2d(-90, 90, 15, -45, 45, 9)
    ds_in_cf['data'] = xe.data.wave_smooth(ds_in_cf['lon'], ds_in_cf['lat'])
    ds_out_cf['data_ref'] = xe.data.wave_smooth(ds_out_cf['lon'], ds_out_cf['lat']).chunk(
        {'lat': 5, 'lon': 5}
    )

    # Generating weights in serial and parallel
    regridder = xe.Regridder(ds_in_cf, ds_out_cf, 'conservative')
    para_regridder = xe.Regridder(ds_in_cf, ds_out_cf, 'conservative', parallel=True)

    # weights should be identical between serial and parallel
    assert all(regridder.w.data.data == para_regridder.w.data.data)

    # Ensure para weight gen works with locstream_in as well
    reggrider_locs = xe.Regridder(ds_locs, ds_out_chunked, 'nearest_s2d', locstream_in=True)
    para_regridder_locs = xe.Regridder(
        ds_locs, ds_out_chunked, 'nearest_s2d', parallel=True, locstream_in=True
    )
    assert all(reggrider_locs.w.data.data == para_regridder_locs.w.data.data)

    # Same as above with locstream_out
    regridder_locs = xe.Regridder(ds_in, ds_locs, 'nearest_s2d', locstream_out=True)
    para_regridder_locs = xe.Regridder(
        ds_in, ds_locs_chunked, 'nearest_s2d', parallel=True, locstream_out=True
    )
    assert all(regridder_locs.w.data.data == para_regridder_locs.w.data.data)


def test_para_weight_gen_errors():
    with pytest.raises(ValueError, match='requires the output grid to have chunks'):
        xe.Regridder(ds_in, ds_out, 'conservative', parallel=True)


def test_regrid_dataset():
    # xarray.Dataset containing in-memory numpy array
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')

    # `ds_out` already refers to output grid object
    # TODO: use more consistent variable namings across tests
    ds_result = regridder(ds_in)

    # output should contain all data variables
    assert set(ds_result.data_vars.keys()) == set(ds_in.data_vars.keys())

    # compare with analytical solution
    rel_err = (ds_out['data_ref'] - ds_result['data']) / ds_out['data_ref']
    assert np.max(np.abs(rel_err)) < 0.05

    # data over broadcasting dimensions should agree
    assert_almost_equal(
        ds_in['data4D'].values.mean(axis=(2, 3)),
        ds_result['data4D'].values.mean(axis=(2, 3)),
        decimal=10,
    )

    assert ds_result['data4D'].dtype == np.dtype('f8')
    assert ds_result['data4D_f4'].dtype == np.dtype('f4')

    # check metadata
    xr.testing.assert_identical(ds_result['time'], ds_in['time'])
    xr.testing.assert_identical(ds_result['lev'], ds_in['lev'])
    assert_equal(ds_result['lat'].values, ds_out['lat'].values)
    assert_equal(ds_result['lon'].values, ds_out['lon'].values)

    # Allow (but skip) other non spatial variables
    ds_result2 = regridder(ds_in.assign(nonspatial=ds_in.x * ds_in.time))
    xr.testing.assert_identical(ds_result2, ds_result)


def test_regrid_dataset_extracoords():
    ds_out2 = ds_out.copy().assign_coords(
        x=np.arange(24),
        y=np.arange(20),  # coords to be transfered
        latitude_longitude=xr.DataArray(),  # grid_mapping
        bogus=ds_out.lev * ds_out.lon,  # coords not to be transfered
        scalar1=1,  #
        scalar2=1,  #
    )
    ds_out2['data_ref'].attrs['grid_mapping'] = 'latitude_longitude'
    ds_out2['data4D_ref'].attrs['grid_mapping'] = 'latitude_longitude'

    ds_in2 = ds_in.assign_coords(scalar2=5)
    regridder = xe.Regridder(ds_in, ds_out2, 'conservative')
    ds_result = regridder(ds_in2)

    assert 'x' in ds_result.coords
    assert 'y' in ds_result.coords
    assert 'bogus' not in ds_result.coords
    assert 'scalar1' not in ds_result.coords
    assert ds_result.scalar2 == 5
    assert 'latitude_longitude' in ds_result.coords


@pytest.mark.parametrize('scheduler', dask_schedulers)
def test_regrid_dataset_dask(request, scheduler):
    scheduler = request.getfixturevalue(scheduler)
    # xarray.Dataset containing dask array
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')

    # `ds_out` already refers to output grid object
    ds_result = regridder(ds_in.chunk())

    # output should contain all data variables
    assert set(ds_result.data_vars.keys()) == set(ds_in.data_vars.keys())
    assert dask.is_dask_collection(ds_result)
    assert ds_result.data.dtype == ds_in.data.dtype

    ds_in_f4 = ds_in.copy()
    ds_in_f4['data'] = ds_in_f4.data.astype('float32')
    ds_in_f4['data4D'] = ds_in_f4.data4D.astype('float32')
    ds_result = regridder(ds_in_f4.chunk())
    assert ds_result.data.dtype == 'float32'


def test_regrid_dataset_to_locstream():
    # xarray.Dataset containing in-memory numpy array

    regridder = xe.Regridder(ds_in, ds_locs, 'bilinear', locstream_out=True)
    regridder(ds_in)


@pytest.mark.parametrize('transpose', [True, False])
def test_build_regridder_with_masks(transpose):
    dsi = ds_in.copy()
    mask = xr.DataArray(np.random.randint(2, size=ds_in['data'].shape), dims=('y', 'x'))
    if transpose:
        mask = mask.T
    dsi['mask'] = mask
    # 'patch' is too slow to test
    for method in [
        'bilinear',
        'conservative',
        'conservative_normed',
        'nearest_s2d',
        'nearest_d2s',
    ]:
        regridder = xe.Regridder(dsi, ds_out, method)

        # check screen output
        assert repr(regridder) == str(regridder)
        assert 'xESMF Regridder' in str(regridder)
        assert method in str(regridder)


def test_regrid_dataset_from_locstream():
    # xarray.Dataset containing in-memory numpy array

    regridder = xe.Regridder(ds_locs, ds_in, 'nearest_s2d', locstream_in=True)
    regridder(ds_locs)


def test_ds_to_ESMFlocstream():
    from xesmf.frontend import ds_to_ESMFlocstream

    locstream, shape, names = ds_to_ESMFlocstream(ds_locs)
    assert isinstance(locstream, ESMF.LocStream)
    assert shape == (
        1,
        4,
    )
    assert names == ('locations',)
    with pytest.raises(ValueError):
        locstream, shape, names = ds_to_ESMFlocstream(ds_in)
    ds_bogus = ds_in.copy()
    ds_bogus['lon'] = ds_locs['lon']
    with pytest.raises(ValueError):
        locstream, shape, names = ds_to_ESMFlocstream(ds_bogus)


def test_ds_to_ESMFmesh():
    # Mesh explicit path test
    from xesmf.frontend import ds_to_ESMFmesh

    try:
        import esmpy as ESMF
    except ImportError:
        import ESMF

    mesh, shape, names = ds_to_ESMFmesh(ds_mesh)

    assert isinstance(mesh, ESMF.Mesh)
    assert shape == (1, ds_mesh.sizes['n_face'])
    assert names == ('n_face',)

    mesh.destroy()


def test_ds_to_ESMFmesh_node_location():
    from xesmf.frontend import ds_to_ESMFmesh

    mesh, shape, names = ds_to_ESMFmesh(ds_mesh, mesh_location='node')

    assert isinstance(mesh, ESMF.Mesh)
    assert shape == (1, ds_mesh.sizes['n_node'])
    assert names == ('n_node',)

    mesh.destroy()


def test_ds_to_ESMFmesh_with_ugrid_topology():
    # Test ugrid topology
    from xesmf.frontend import ds_to_ESMFmesh

    try:
        import esmpy as ESMF
    except ImportError:
        import ESMF

    ds_mesh_topology = ds_mesh.rename(
        {
            'node_lon': 'mesh_node_x',
            'node_lat': 'mesh_node_y',
            'face_lon': 'mesh_face_x',
            'face_lat': 'mesh_face_y',
            'face_node_connectivity': 'mesh_face_nodes',
        }
    )

    ds_mesh_topology['mesh'] = xr.DataArray(
        data=0,
        attrs={
            'cf_role': 'mesh_topology',
            'node_coordinates': 'mesh_node_x mesh_node_y',
            'face_coordinates': 'mesh_face_x mesh_face_y',
            'face_node_connectivity': 'mesh_face_nodes',
        },
    )

    mesh, shape, names = ds_to_ESMFmesh(ds_mesh_topology)

    assert isinstance(mesh, ESMF.Mesh)
    assert shape == (1, ds_mesh_topology.sizes['n_face'])
    assert names == ('n_face',)

    mesh.destroy()


@pytest.mark.parametrize(
    'node_coordinates,match',
    [
        (None, 'node_coordinates'),
        ('mesh_node_x missing_node_y', 'missing node coordinate variables'),
    ],
)
def test_ds_to_ESMFmesh_with_invalid_ugrid_topology(node_coordinates, match):
    """This test covers both when topology info is missing(node coordinates) and
    when it's provided with wrong values"""
    from xesmf.frontend import ds_to_ESMFmesh

    ds_mesh_topology = ds_mesh.rename(
        {
            'node_lon': 'mesh_node_x',
            'node_lat': 'mesh_node_y',
            'face_lon': 'mesh_face_x',
            'face_lat': 'mesh_face_y',
            'face_node_connectivity': 'mesh_face_nodes',
        }
    )

    attrs = {
        'cf_role': 'mesh_topology',
        'face_coordinates': 'mesh_face_x mesh_face_y',
        'face_node_connectivity': 'mesh_face_nodes',
    }
    # First one is with missing node coordinates
    if node_coordinates is not None:
        attrs['node_coordinates'] = node_coordinates

    ds_mesh_topology['mesh'] = xr.DataArray(data=0, attrs=attrs)

    with pytest.raises(ValueError, match=match):
        ds_to_ESMFmesh(ds_mesh_topology)


def test_ds_to_ESMFmesh_overrides_with_invalid_topology():
    """If explicit mesh variables are present in the dataset, invalid mesh_topology
    metadata should not prevent mesh construction. Connectivity with
    1-based indexing should also be accepted when start_index=1 is provided."""
    from xesmf.frontend import ds_to_ESMFmesh

    try:
        import esmpy as ESMF
    except ImportError:
        import ESMF

    ds = ds_mesh.copy()

    fill_value = ds['face_node_connectivity'].attrs.get('_FillValue', -1)
    connectivity = ds['face_node_connectivity'].data.copy()
    valid = connectivity != fill_value
    connectivity[valid] += 1

    ds['face_node_connectivity'] = xr.DataArray(
        connectivity,
        dims=ds['face_node_connectivity'].dims,
        attrs={
            **ds['face_node_connectivity'].attrs,
            'start_index': 1,
        },
    )

    ds['mesh'] = xr.DataArray(
        data=0,
        attrs={
            'cf_role': 'mesh_topology',
            'node_coordinates': 'missing_node_x missing_node_y',
            'face_coordinates': 'missing_face_x missing_face_y',
            'face_node_connectivity': 'missing_face_nodes',
        },
    )

    mesh, shape, names = ds_to_ESMFmesh(ds)

    assert isinstance(mesh, ESMF.Mesh)
    assert shape == (1, ds.sizes['n_face'])
    assert names == ('n_face',)

    mesh.destroy()


def test_ds_to_ESMFmesh_with_xyz():
    from xesmf.frontend import ds_to_ESMFmesh

    try:
        import esmpy as ESMF
    except ImportError:
        import ESMF

    mesh, shape, names = ds_to_ESMFmesh(ds_mesh_xyz)

    assert isinstance(mesh, ESMF.Mesh)
    assert shape == (1, ds_mesh_xyz.sizes['n_face'])
    assert names == ('n_face',)

    mesh.destroy()


def test_ds_to_ESMFmesh_with_xyz_ugrid_topology():
    from xesmf.frontend import ds_to_ESMFmesh

    try:
        import esmpy as ESMF
    except ImportError:
        import ESMF

    ds_mesh_xyz_topology = ds_mesh_xyz.rename(
        {
            'node_x': 'mesh_node_x',
            'node_y': 'mesh_node_y',
            'node_z': 'mesh_node_z',
            'face_x': 'mesh_face_x',
            'face_y': 'mesh_face_y',
            'face_z': 'mesh_face_z',
            'face_node_connectivity': 'mesh_face_nodes',
        }
    )

    ds_mesh_xyz_topology['mesh'] = xr.DataArray(
        data=0,
        attrs={
            'cf_role': 'mesh_topology',
            'node_coordinates': 'mesh_node_x mesh_node_y mesh_node_z',
            'face_coordinates': 'mesh_face_x mesh_face_y mesh_face_z',
            'face_node_connectivity': 'mesh_face_nodes',
        },
    )

    mesh, shape, names = ds_to_ESMFmesh(ds_mesh_xyz_topology)

    assert isinstance(mesh, ESMF.Mesh)
    assert shape == (1, ds_mesh_xyz_topology.sizes['n_face'])
    assert names == ('n_face',)

    mesh.destroy()


@pytest.mark.parametrize('use_dask', [True, False])
@pytest.mark.parametrize('poly,exp', list(zip(polys, exps_polys)))
def test_spatial_averager(poly, exp, use_dask):
    if isinstance(poly, (Polygon, MultiPolygon)):
        poly = [poly]
    if use_dask:
        ds_in = ds_savg.chunk(lat=10)
    else:
        ds_in = ds_savg
    savg = xe.SpatialAverager(ds_in, poly, geom_dim_name='my_geom')
    out = savg(ds_in.abc)
    assert_allclose(out, exp, rtol=1e-3)

    assert 'my_geom' in out.dims


def test_spatial_averager_warns():
    with pytest.warns(UserWarning, match=r'contains large \(> 1°\) segments.'):
        xe.SpatialAverager(ds_savg, [polys_raw[0]], geom_dim_name='my_geom')


def test_spatial_averager_with_zonal_region():
    # We expect the spatial average for all regions to be one
    zonal_south = Polygon([(0, -90), (10, 0), (0, 0)])
    zonal_north = Polygon([(0, 90), (10, 0), (0, 0)])
    zonal_short = Polygon([(0, -10), (10, -10), (10, 10), (0, 10)])
    zonal_full = Polygon([(0, -90), (10, 0), (0, 90), (0, 0)])  # This yields 0... why?

    polys = [zonal_south, zonal_north, zonal_short, zonal_full]
    polys = segmentize(polys, 0.9)

    # Create field of ones on a global grid
    ds = xe.util.grid_global(20, 12, cf=True)
    ds['a'] = xr.DataArray(
        np.ones((ds.lon.size, ds.lat.size)),
        coords={'lat': ds.lat, 'lon': ds.lon},
        dims=('lon', 'lat'),
    )
    out = xe.SpatialAverager(ds, polys)(ds.a)
    assert_allclose(out, 1, rtol=1e-3)


@pytest.mark.filterwarnings('ignore:`polys` contains large')
def test_compare_weights_from_poly_and_grid():
    """Confirm that the weights are identical when they are computed from a grid->grid and grid->poly."""
    pytest.importorskip(
        'cf_xarray', minversion='0.10.9', reason='cf-xarray 0.10.8 broken for singleton coordinates'
    )
    # Global grid
    ds = xe.util.grid_global(20, 12, cf=True)

    # A single destination tile
    tile = xe.util.cf_grid_2d(-40, -80, -40, 0, -80, -80)
    ds['a'] = xr.DataArray(
        np.ones((ds.lon.size, ds.lat.size)),
        coords={'lat': ds.lat, 'lon': ds.lon},
        dims=('lon', 'lat'),
    )

    # Create polygon from tile corners
    x1, x2 = tile.lon_bounds.isel(lon=0)
    y1, y2 = tile.lat_bounds.isel(lat=0)
    poly = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])

    # Regrid using two identical destination grids (in theory)
    rgrid = xe.Regridder(ds, tile, method='conservative')
    rpoly = xe.SpatialAverager(ds, [poly])

    # Visualize the weights
    wg = np.reshape(rgrid.weights.data.todense(), ds.a.T.shape)
    wp = np.reshape(rpoly.weights.data.todense(), ds.a.T.shape)

    # Normally, weights should be identical, but this fails
    np.testing.assert_array_almost_equal(wg, wp)

    # Check that source area affects weights
    ds['wg'] = (('lat', 'lon'), wg)
    ds['wp'] = (('lat', 'lon'), wp)
    # i.e. weights are larger for a cell closer to the equator, considering two completely covered cells
    assert ds.wg.sel(lon=-70, lat=-60) > ds.wg.sel(lon=-70, lat=-72)


def test_polys_to_ESMFmesh():
    from xesmf.frontend import polys_to_ESMFmesh

    # No overlap but multi + holes
    with warnings.catch_warnings(record=True) as rec:
        mesh, shape = polys_to_ESMFmesh([polys[1], polys[2], polys[4]])

    assert isinstance(mesh, ESMF.Mesh)
    assert shape == (1, 4)
    assert len(rec) == 1
    assert 'Some passed polygons have holes' in rec[0].message.args[0]


@pytest.mark.parametrize(
    'method, skipna, na_thres, nvalid',
    [
        ('bilinear', False, 1.0, 380),
        ('bilinear', True, 1.0, 395),
        ('bilinear', True, 0.0, 380),
        ('bilinear', True, 0.5, 388),
        ('bilinear', True, 1.0, 395),
        ('conservative', False, 1.0, 385),
        ('conservative', True, 1.0, 394),
        ('conservative', True, 0.0, 385),
        ('conservative', True, 0.5, 388),
        ('conservative', True, 1.0, 394),
    ],
)
def test_skipna(method, skipna, na_thres, nvalid):
    dai = ds_in['data4D'].copy()
    dai[0, 0, 4:6, 4:6] = np.nan
    rg = xe.Regridder(ds_in, ds_out, method)
    dao = rg(dai, skipna=skipna, na_thres=na_thres)
    assert int(dao[0, 0, 1:-1, 1:-1].notnull().sum()) == nvalid


def test_non_cf_latlon():
    ds_in_noncf = ds_in.copy()
    ds_in_noncf.lon.attrs = {}
    ds_in_noncf.lat.attrs = {}
    # Test non-CF lat/lon extraction for both DataArray and Dataset
    xe.Regridder(ds_in_noncf['data'], ds_out, 'bilinear')
    xe.Regridder(ds_in_noncf, ds_out, 'bilinear')


@pytest.mark.parametrize(
    'var_renamer,dim_out',
    [
        ({}, 'locations'),
        ({'lon': {'locations': 'foo'}, 'lat': {'locations': 'foo'}}, 'foo'),
        ({'lon': {'locations': 'foo'}, 'lat': {'locations': 'bar'}}, None),
    ],
)
def test_locstream_dim_name(var_renamer, dim_out):
    ds_locs_renamed = ds_locs.copy()
    for var, renamer in var_renamer.items():
        ds_locs_renamed[var] = ds_locs_renamed[var].rename(renamer)

    if dim_out is None:
        with pytest.raises(ValueError, match='not specified along the same dimension'):
            regridder = xe.Regridder(ds_in, ds_locs_renamed, 'bilinear', locstream_out=True)
    else:
        regridder = xe.Regridder(ds_in, ds_locs_renamed, 'bilinear', locstream_out=True)
        expected = {'lev', 'time', 'x_b', 'y_b', dim_out}
        actual = set(regridder(ds_in).dims)
        assert expected == actual


def test_spatial_averager_mask():
    poly = Polygon([[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]])
    ds = ds_savg.copy(deep=True)
    ds.abc[1, 1] = np.nan
    savg = xe.SpatialAverager(ds, [poly], geom_dim_name='my_geom')

    # Without mask, we expect NaNs to propagate
    out = savg(ds.abc)
    assert out.isnull()

    # With masking, the NaN should be ignored.
    mask = ds.abc.notnull()
    dsm = ds.assign(
        mask=mask.T
    )  # TODO: open an issue about the fact that this fails without a transpose.
    savg = xe.SpatialAverager(dsm, [poly], geom_dim_name='my_geom')
    out = savg(dsm.abc)
    assert_allclose(out, 2, rtol=1e-3)


def test_post_mask_source():
    # Define source and target grids
    ds_in = xr.Dataset(
        {'lat': (['lat'], np.linspace(1, 10, 10)), 'lon': (['lon'], np.linspace(1, 10, 10))}
    )
    ds_out = xr.Dataset(
        {'lat': (['lat'], np.linspace(0, 15, 20)), 'lon': (['lon'], np.linspace(0, 15, 20))}
    )

    # Build regridder with post_source_mask='domain_edge'
    regridder = xe.Regridder(ds_in, ds_out, 'nearest_s2d', post_mask_source='domain_edge')

    # Regridding
    da_in = xr.DataArray(np.ones((10, 10)), dims=['lat', 'lon'])
    da_in[0, :] = 10  # top edge
    da_in[-1, :] = 10  # bottom edge
    da_out = regridder(da_in)

    # Check that edge values (10) did not make it into the result
    assert not np.any(da_out.values > 1), 'Edge contributions were not removed'

    # Check that cells outside the original domain are 0
    lat_mask = (ds_out.lat >= 10) | (ds_out.lat <= 1)
    lon_mask = (ds_out.lon >= 10) | (ds_out.lon <= 1)
    assert np.all(da_out.sel(lat=lat_mask).values == 0)
    assert np.all(da_out.sel(lon=lon_mask).values == 0)


def test_post_mask_source_exceptions():
    # LocStream source should give an exception
    ds_src = xr.Dataset(
        {
            'lat': (['location'], np.linspace(-90, 90, 5)),
            'lon': (['location'], np.linspace(-180, 180, 5)),
        }
    )
    ds_dst = xe.util.grid_global(5, 5)
    with pytest.raises(ValueError, match="post_mask_source='domain_edge' is only supported.*"):
        xe.Regridder(
            ds_src, ds_dst, 'nearest_s2d', post_mask_source='domain_edge', locstream_in=True
        )

    # Not using an array-like should give an exception
    ds_src = xe.util.grid_global(10, 10)

    class NotArrayLike:
        def __array__(self, dtype=None):
            raise ValueError

    with pytest.raises(TypeError, match='must be array-like of integers'):
        xe.Regridder(ds_src, ds_dst, 'bilinear', post_mask_source=NotArrayLike())

    # Not using integer indices should give an exception
    bad_index_mask = np.array([0.1, 2.5, 3.7])
    with pytest.raises(TypeError, match='must be of integer type'):
        xe.Regridder(ds_src, ds_dst, 'bilinear', post_mask_source=bad_index_mask)

    # Using out of bounds indices should give an exception
    bad_index_mask = np.array([100, 200, 300, 400, 500, 600, 700])
    with pytest.raises(ValueError, match='indices are out of valid range \\[0, 648\\)'):
        xe.Regridder(ds_src, ds_dst, 'bilinear', post_mask_source=bad_index_mask)


def test_post_mask_source_parallel_mode():
    # Create source and destination grids
    ds_src = xe.util.grid_global(10, 10)
    ds_dst = xe.util.grid_global(15, 15)

    # Chunk destination data to enable parallel mode
    mask = np.ones((12, 24))
    ds_dst['mask'] = xr.DataArray(data=mask, dims=('y', 'x'))
    ds_dst = ds_dst.chunk({'y': 12, 'x': 12})

    # Define source data with known values
    data = xr.DataArray(
        np.ones((18, 36)),
        dims=['y', 'x'],
        coords={'lat': ds_src['lat'], 'lon': ds_src['lon']},
    )

    # Choose some source indices to mask (e.g., corners)
    mask_indices = np.array([0, 1, 2, 3, 4])

    # Create regridder with post_mask_source and parallel=True
    regridder = xe.Regridder(
        ds_src,
        ds_dst,
        'nearest_s2d',
        post_mask_source=mask_indices,
        parallel=True,
        unmapped_to_nan=True,
    )

    # Regrid and compute the result
    result = regridder(data).compute()

    # Assert that the result contains NaNs
    assert result.shape == (12, 24)
    assert isinstance(result, xr.DataArray)
    assert result.isnull().any()


def test_locstream_input_grid_output_with_target_mask_applied():
    # Create locstream input (6 coordinate points)
    locstream_in = xr.Dataset(
        {'var': xr.DataArray(np.ones((6)), dims=['location'])},
        coords={
            'lat': ('location', np.linspace(0, 5, 6)),
            'lon': ('location', np.linspace(0, 10, 6)),
        },
    )

    # Create Grid output with target mask (3x3 grid)
    ds_out = xe.util.cf_grid_2d(0, 10, 10.0 / 3.0, 0, 5, 5.0 / 3.0)
    target_mask_2d = np.ones((3, 3), dtype=bool)
    target_mask_2d[-1, :] = False
    ds_out['target_mask'] = xr.DataArray(target_mask_2d, dims=['lat', 'lon'])

    # Create Grid output with target mask (3x3 grid)
    ds_out = xe.util.cf_grid_2d(0, 10, 10.0 / 3.0, 0, 5, 5.0 / 3.0)
    target_mask_2d = np.ones((3, 3), dtype=bool)
    target_mask_2d[-1, :] = False
    ds_out['mask'] = xr.DataArray(target_mask_2d, dims=['lat', 'lon'])

    # Generate weights
    regridder = xe.Regridder(
        ds_in=locstream_in, ds_out=ds_out, method='nearest_s2d', locstream_in=True
    )

    # Apply weights and check results - the northmost cells should be masked
    da_out = regridder(locstream_in)['var']
    assert np.all(np.isnan(da_out[-1, :]))
    assert np.all(da_out[:-1, :] == 1)


def test_input_output_dims():
    # The only way that inputs_dims is necessary is when numpy arrays are passed through dictionaries
    grid_in = {'lon': ds_in.lon.values, 'lat': ds_in.lat.values}
    grid_out = {'lon': ds_out.lon.values, 'lat': ds_out.lat.values}

    regridder = xe.Regridder(
        grid_in, grid_out, 'bilinear', input_dims=('y', 'x'), output_dims=('y2', 'x2')
    )
    ds_result = regridder(ds_in.data.T)

    # Check the dimensions of the output
    assert 'y2' in ds_result.dims
    assert 'x2' in ds_result.dims

    # Check that the shapes match the output grid
    assert ds_result['y2'].shape == ds_out['y'].shape
    assert ds_result['x2'].shape == ds_out['x'].shape


@pytest.mark.parametrize('output_dims', [None, ('y_out', 'x_out')])
def test_rectilinear_dict_output_dims(output_dims):
    source = {'lat': np.arange(3.0), 'lon': np.arange(4.0)}
    target = {'lat': source['lat'][1:], 'lon': source['lon'][1:]}
    source_values = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=('y', 'x'))
    kwargs = {} if output_dims is None else {'output_dims': output_dims}
    regridder = xe.Regridder(source, target, 'nearest_s2d', input_dims=('y', 'x'), **kwargs)

    result = regridder(source_values)

    expected_dims = output_dims or ('lat', 'lon')
    assert result.dims == expected_dims
    assert result.lat.dims == expected_dims[:1]
    assert result.lon.dims == expected_dims[1:]
    assert_array_equal(result.lat.values, target['lat'])
    assert_array_equal(result.lon.values, target['lon'])
    assert_array_equal(result.values, source_values.values[1:, 1:])


def test_weight_caching_bit_identical_and_repeatable():
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')
    indata = ds_in['data4D'].values

    first = regridder(indata)
    second = regridder(indata)
    assert_array_equal(first, second)

    # Reference: an uncached evaluation of the same weight values.
    coo = regridder.weights.data
    fresh = sparse.COO(coo.coords.copy(), coo.data.copy(), shape=coo.shape)
    reference = regridder._regrid(
        indata,
        fresh,
        shape_in=regridder.shape_in,
        shape_out=regridder.shape_out,
        skipna=False,
        na_thres=1.0,
    )
    assert_array_equal(first, reference)


def test_weight_replacement_reenables_caching():
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')
    indata = ds_in['data4D'].values
    before = regridder(indata)

    regridder.weights = regridder.weights * 0.5
    assert getattr(regridder.weights.data, '_cache', None) is None
    after = regridder(indata)
    assert_array_equal(after, before * 0.5)
    assert getattr(regridder.weights.data, '_cache', None) is not None


def test_unpickled_regridder_reenables_caching():
    import pickle

    regridder = xe.Regridder(ds_in, ds_out, 'conservative')
    indata = ds_in['data4D'].values
    expected = regridder(indata)

    restored = pickle.loads(pickle.dumps(regridder))
    assert getattr(restored.weights.data, '_cache', None) is None
    actual = restored(indata)
    assert getattr(restored.weights.data, '_cache', None) is not None
    assert_array_equal(actual, expected)


def test_cached_weights_are_collectible():
    import gc
    import weakref

    regridder = xe.Regridder(ds_in, ds_out, 'conservative')
    regridder(ds_in['data4D'].values)
    ref = weakref.ref(regridder.weights.data)
    del regridder
    gc.collect()
    assert ref() is None


def test_dask_path_does_not_populate_weight_cache():
    regridder = xe.Regridder(ds_in, ds_out, 'conservative')
    indata = dask.array.from_array(ds_in['data4D'].values, chunks=(2, 2, -1, -1))
    regridder(indata).compute()
    assert getattr(regridder.weights.data, '_cache', None) is None


def test_regridder_dictionary_mask():
    lon = np.array([0.0, 1.0, 2.0])
    lat = np.array([0.0, 1.0])
    mask = np.array([[1, 0, 1], [1, 1, 0]])
    grid = {'lon': lon, 'lat': lat, 'mask': mask}
    labeled = xr.Dataset({'mask': (('lat', 'lon'), mask)}, coords={'lon': lon, 'lat': lat})
    target = {'lon': lon, 'lat': lat}
    actual = xe.Regridder(grid, target, 'bilinear')
    expected = xe.Regridder(labeled, target, 'bilinear')
    assert_array_equal(actual.weights.data.todense(), expected.weights.data.todense())


@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('with_bounds', [False, True])
def test_conservative_lon_across_seam(with_bounds, descending):
    # GH 454, rectilinear longitudes in 0-360 crossing the 0 meridian
    def make_grid(lon):
        lat = np.arange(-80, 81, 20.0)
        ds = xr.Dataset(
            coords={
                'lat': ('lat', lat, {'units': 'degrees_north'}),
                'lon': ('lon', lon, {'units': 'degrees_east'}),
            }
        )
        if with_bounds:
            ds['lat_bnds'] = (('lat', 'bnds'), np.stack([lat - 10, lat + 10], axis=-1))
            lon_bnds = np.stack([lon - 10, lon + 10], axis=-1)
            if descending:
                lon_bnds = lon_bnds[:, ::-1]
            ds['lon_bnds'] = (('lon', 'bnds'), lon_bnds % 360 if lon.max() > 180 else lon_bnds)
            ds['lat'].attrs['bounds'] = 'lat_bnds'
            ds['lon'].attrs['bounds'] = 'lon_bnds'
        return ds

    lon = np.arange(-60, 61, 20.0)
    if descending:
        lon = lon[::-1]
    ds_out = xe.util.cf_grid_2d(-45, 46, 30, -60, 61, 30)
    data = np.random.default_rng(0).random((9, lon.size))

    expected = xe.Regridder(make_grid(lon), ds_out, 'conservative')(data)
    regridder = xe.Regridder(make_grid(lon % 360), ds_out, 'conservative')
    np.testing.assert_allclose(regridder(data), expected)
    assert np.all(expected > 0)
