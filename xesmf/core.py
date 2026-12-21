"""
Core classes for xESMF.

These are children of ESMPy's classes that implemented construction from xarray objects.
"""

import warnings

try:
    import esmpy as ESMF
except ImportError:
    import ESMF

import numpy as np
import numpy.lib.recfunctions as nprec
import xarray as xr
from shapely.geometry import MultiPolygon, Polygon

from .util import _get_lon_lat, _get_lon_lat_bounds, warn_f_contiguous, warn_lat_range


# TODO store xr coords in object
class Grid(ESMF.Grid):

    @staticmethod
    def as_2d_mesh(lon, lat):
        """Ensures 2D lon and lat."""
        if (lon.ndim, lat.ndim) == (2, 2):
            assert lon.shape == lat.shape, 'lon and lat should have same shape'
        elif (lon.ndim, lat.ndim) == (1, 1):
            lon, lat = np.meshgrid(lon, lat)
        else:
            raise ValueError('lon and lat should be both 1D or 2D')

        return lon, lat

    @classmethod
    def from_xarray(cls, ds, need_bounds=False, periodic=None, append=None):
        """
        Create :py:class:`ESMF.Grid` object from xarray Dataset or dictionary.

        Parameters
        ----------
        ds : xarray Dataset or dictionary
            Contains variables ``lon``, ``lat``,
            and optionally ``lon_b``, ``lat_b`` if need_bounds=True.

            Shape should be ``(n_lat, n_lon)`` or ``(n_y, n_x)``,
            as normal C or Python ordering. Will be then tranposed to F-ordered.

        need_bounds : bool, optional
            Need cell boundary values?

        periodic : bool, optional
            Periodic in longitude?

        Returns
        -------
        grid
            ESMF.Grid object
        shape
            Shape of the grid
        dim_names
            Dimension names of the grid

        """
        # use np.asarray(dr) instead of dr.values, so it also works for dictionary

        lon, lat = _get_lon_lat(ds)
        if hasattr(lon, 'dims'):
            if lon.ndim == 1:
                dim_names = lat.dims + lon.dims
            else:
                dim_names = lon.dims
        else:
            dim_names = None
        lon, lat = cls.as_2d_mesh(np.asarray(lon), np.asarray(lat))

        if 'mask' in ds:
            # Ensure mask has same dim order as coordinates, and then tranpose for F-order, as below
            if dim_names is None:
                mask = np.asarray(ds['mask']).T
            else:
                mask = np.asarray(ds['mask'].transpose(*reversed(dim_names)))
        else:
            mask = None

        # tranpose the arrays so they become Fortran-ordered
        grid = cls.from_coords(lon.T, lat.T, periodic=periodic, mask=mask)

        if need_bounds:
            lon_b, lat_b = _get_lon_lat_bounds(ds)
            lon_b, lat_b = cls.as_2d_mesh(np.asarray(lon_b), np.asarray(lat_b))
            grid.add_corner(lon_b.T, lat_b.T)

        return grid, dim_names

    @classmethod
    def from_coords(cls, lon, lat, periodic=False, mask=None):
        """
        Create an ESMF.Grid object, for constructing ESMF.Field and ESMF.Regrid.

        Parameters
        ----------
        lon, lat : 2D numpy array
             Longitude/Latitude of cell centers.

             Recommend Fortran-ordering to match ESMPy internal.

             Shape should be ``(Nlon, Nlat)`` for rectilinear grid,
             or ``(Nx, Ny)`` for general quadrilateral grid.

        periodic : bool, optional
            Periodic in longitude? Default to False.
            Only useful for source grid.

        mask : 2D numpy array, optional
            Grid mask. According to the ESMF convention, masked cells
            are set to 0 and unmasked cells to 1.

            Shape should be ``(Nlon, Nlat)`` for rectilinear grid,
            or ``(Nx, Ny)`` for general quadrilateral grid.

        Returns
        -------
        grid : ESMF.Grid object
        """

        # ESMPy expects Fortran-ordered array.
        # Passing C-ordered array will slow down performance.
        for a in [lon, lat]:
            warn_f_contiguous(a)

        warn_lat_range(lat)

        # ESMF.Grid can actually take 3D array (lon, lat, radius),
        # but regridding only works for 2D array
        assert lon.ndim == 2, 'Input grid must be 2D array'
        assert lon.shape == lat.shape, 'lon and lat must have same shape'

        staggerloc = ESMF.StaggerLoc.CENTER  # actually just integer 0

        if periodic:
            num_peri_dims = 1
        else:
            num_peri_dims = None

        # ESMPy documentation claims that if staggerloc and coord_sys are None,
        # they will be set to default values (CENTER and SPH_DEG).
        # However, they actually need to be set explicitly,
        # otherwise grid._coord_sys and grid._staggerloc will still be None.
        grid = cls(
            np.array(lon.shape),
            staggerloc=staggerloc,
            coord_sys=ESMF.CoordSys.SPH_DEG,
            num_peri_dims=num_peri_dims,
        )

        # The grid object points to the underlying Fortran arrays in ESMF.
        # To modify lat/lon coordinates, need to get pointers to them
        lon_pointer = grid.get_coords(coord_dim=0, staggerloc=staggerloc)
        lat_pointer = grid.get_coords(coord_dim=1, staggerloc=staggerloc)

        # Use [...] to avoid overwritting the object. Only change array values.
        lon_pointer[...] = lon
        lat_pointer[...] = lat

        # Follows SCRIP convention where 1 is unmasked and 0 is masked.
        # See https://github.com/NCPP/ocgis/blob/61d88c60e9070215f28c1317221c2e074f8fb145/src/ocgis/regrid/base.py#L391-L404
        if mask is not None:
            # remove fractional values
            mask = np.where(mask == 0, 0, 1)
            # convert array type to integer (ESMF compat)
            grid_mask = mask.astype(np.int32)
            if not (grid_mask.shape == lon.shape):
                raise ValueError(
                    'mask must have the same shape as the latitude/longitude '
                    'coordinates, got: mask.shape = %s, lon.shape = %s' % (mask.shape, lon.shape)
                )
            grid.add_item(ESMF.GridItem.MASK, staggerloc=ESMF.StaggerLoc.CENTER, from_file=False)
            grid.mask[0][:] = grid_mask

        return grid

    def add_corner(self, lon_b, lat_b):
        """
        Add corner information to self for conservative regridding.

        Not needed for other methods like bilinear or nearest neighbour.

        Parameters
        ----------
        lon_b, lat_b : 2D numpy array
            Longitute/Latitude of cell corner
            Recommend Fortran-ordering to match ESMPy internal.
            Shape should be ``(Nlon+1, Nlat+1)``, or ``(Nx+1, Ny+1)``
        """

        # codes here are almost the same as Grid.from_xarray(),
        # except for the "staggerloc" keyword
        staggerloc = ESMF.StaggerLoc.CORNER  # actually just integer 3

        for a in [lon_b, lat_b]:
            warn_f_contiguous(a)

        warn_lat_range(lat_b)

        assert lon_b.ndim == 2, 'Input grid must be 2D array'
        assert lon_b.shape == lat_b.shape, 'lon_b and lat_b must have same shape'
        assert np.array_equal(lon_b.shape, self.max_index + 1), 'lon_b should be size (Nx+1, Ny+1)'
        assert (self.num_peri_dims == 0) and (
            self.periodic_dim is None
        ), 'Cannot add corner for periodic grid'

        self.add_coords(staggerloc=staggerloc)

        lon_b_pointer = self.get_coords(coord_dim=0, staggerloc=staggerloc)
        lat_b_pointer = self.get_coords(coord_dim=1, staggerloc=staggerloc)

        lon_b_pointer[...] = lon_b
        lat_b_pointer[...] = lat_b

    def get_shape(self, loc=ESMF.StaggerLoc.CENTER):
        """Return shape of grid for specified StaggerLoc"""
        # We cast explicitly to python's int (numpy >=2)
        return tuple(map(int, self.size[loc]))


class LocStream(ESMF.LocStream):

    @classmethod
    def from_xarray(cls, ds):
        """
        Convert a xarray Dataset or dictionary to a :py:class:`ESMF.LocStream` object.

        Parameters
        ----------
        ds : xarray Dataset or dictionary
            Contains variables ``lon``, ``lat``.

        Returns
        -------
        locstream : ESMF.LocStream object
        """
        lon, lat = _get_lon_lat(ds)
        if hasattr(lon, 'dims'):
            dim_names = lon.dims
        else:
            dim_names = None
        lon, lat = np.asarray(lon), np.asarray(lat)

        locstream = cls.from_coords(lon, lat)
        return locstream, dim_names

    @classmethod
    def from_coords(cls, lon, lat):
        """
        Create an :py:class:`ESMF.LocStream` object, for contrusting ESMF.Field and ESMF.Regrid

        Parameters
        ----------
        lon, lat : 1D numpy array
             Longitude/Latitude of cell centers.

        Returns
        -------
        locstream : ESMF.LocStream object
        """

        if len(lon.shape) > 1:
            raise ValueError('lon can only be 1d')
        if len(lat.shape) > 1:
            raise ValueError('lat can only be 1d')

        assert lon.shape == lat.shape

        location_count = len(lon)

        locstream = cls(location_count, coord_sys=ESMF.CoordSys.SPH_DEG)

        locstream['ESMF:Lon'] = lon.astype(np.dtype('f8'))
        locstream['ESMF:Lat'] = lat.astype(np.dtype('f8'))

        return locstream

    def get_shape(self):
        """Return LocStream shape."""
        return (self.size, 1)


class Mesh(ESMF.Mesh):

    mesh_location = ESMF.MeshLoc.ELEMENT
    """Default location of the data : 'element' (or 'face') or 'node'"""

    @staticmethod
    def _normalize_mesh_location(mesh_location):
        """Return the canonical frontend mesh location name."""
        if mesh_location is None:
            raise ValueError("mesh_location must be 'auto', 'face', 'element', or 'node'")

        mesh_location = mesh_location.lower()
        if mesh_location == 'element':
            return 'face'
        if mesh_location in ('face', 'node'):
            return mesh_location

        raise ValueError("mesh_location must be one of 'face', 'element', or 'node'")

    @classmethod
    def _infer_mesh_location(cls, ds):
        """Infer whether mesh input data is located on nodes or faces.

        Inference first uses UGRID-style ``location`` attributes on data variables.
        If those are absent, variables are classified by whether their dimensions
        match the mesh node or face coordinate dimensions. Mesh topology and
        connectivity variables are ignored.
        """
        if not isinstance(ds, (xr.DataArray, xr.Dataset)):
            raise ValueError(
                'mesh_location cannot be inferred from this input; ' 'pass mesh_location explicitly'
            )

        # to skip the connectivity
        connectivity = cls._get_face_node_connectivity(ds)[0]
        connectivity_name = getattr(connectivity, 'name', None)

        node_coords = cls._get_node_coords(ds)[1]
        face_coords = cls._get_face_coords(ds)[1]

        node_dims = set(cls._get_coord_dim_names(node_coords) or ())
        face_dims = set(cls._get_coord_dim_names(face_coords) or ())

        if isinstance(ds, xr.DataArray):
            variables = [(ds.name, ds)]
        else:
            variables = ds.data_vars.items()
        locations = set()

        for name, var in variables:
            cf_role = var.attrs.get('cf_role', '')

            # Ignore mesh topology and connectivity variables.
            if (
                name == connectivity_name
                or cf_role == 'mesh_topology'
                or cf_role.endswith('_connectivity')
            ):
                continue

            location = var.attrs.get('location')

            if location is not None:
                locations.add(cls._normalize_mesh_location(location))
                continue

            var_dims = set(var.dims)
            uses_node_dim = bool(var_dims & node_dims)
            uses_face_dim = bool(var_dims & face_dims)

            if uses_node_dim and not uses_face_dim:
                locations.add('node')
            elif uses_face_dim and not uses_node_dim:
                locations.add('face')

        if len(locations) == 1:
            return locations.pop()

        if not locations:
            raise ValueError(
                'mesh_location could not be inferred from metadata or dimensions; '
                'pass mesh_location explicitly'
            )

        raise ValueError(
            'multiple mesh locations found in the input dataset; ' 'pass mesh_location explicitly'
        )

    @staticmethod
    def _get_ugrid_topology(ds):
        """Return the UGRID mesh topology variable extracted from ds, if present."""
        for name in ds:
            var = ds[name]
            if getattr(var, 'attrs', {}).get('cf_role') == 'mesh_topology':
                return var
        return None

    @classmethod
    def _get_node_coords(cls, ds):
        """Return node coordinate type and node coordinates extracted from ds."""
        if hasattr(ds, 'uxgrid'):
            if all(hasattr(ds.uxgrid, name) for name in ('node_lon', 'node_lat')):
                return 'latlon', (ds.uxgrid.node_lon, ds.uxgrid.node_lat)

            if all(hasattr(ds.uxgrid, name) for name in ('node_x', 'node_y', 'node_z')):
                return 'xyz', (ds.uxgrid.node_x, ds.uxgrid.node_y, ds.uxgrid.node_z)

        if ('node_lon' in ds and 'node_lat' in ds) or (
            'node_lon' in ds.coords and 'node_lat' in ds.coords
        ):
            return 'latlon', (ds['node_lon'], ds['node_lat'])

        if ('node_x' in ds and 'node_y' in ds and 'node_z' in ds) or (
            'node_x' in ds.coords and 'node_y' in ds.coords and 'node_z' in ds.coords
        ):
            return 'xyz', (ds['node_x'], ds['node_y'], ds['node_z'])

        topology = cls._get_ugrid_topology(ds)
        if topology is not None:
            node_coordinates = topology.attrs.get('node_coordinates')
            if node_coordinates is None:
                raise ValueError('mesh topology variable must define node_coordinates')

            coord_names = node_coordinates.split()
            if len(coord_names) == 2:
                try:
                    return 'latlon', (ds[coord_names[0]], ds[coord_names[1]])
                except KeyError as err:
                    raise ValueError(
                        'mesh topology variable points to missing node coordinate variables'
                    ) from err

            if len(coord_names) == 3:
                try:
                    return 'xyz', (ds[coord_names[0]], ds[coord_names[1]], ds[coord_names[2]])
                except KeyError as err:
                    raise ValueError(
                        'mesh topology variable points to missing node coordinate variables'
                    ) from err

            raise ValueError('mesh topology variable must define two or three node_coordinates')

        raise ValueError(
            'dataset must include node_lon/node_lat, node_x/node_y/node_z, '
            'or UGRID node_coordinates'
        )

    @classmethod
    def _get_face_coords(cls, ds):
        """Return face coordinate type and face coordinates extracted from ds."""
        if hasattr(ds, 'uxgrid'):
            if all(hasattr(ds.uxgrid, name) for name in ('face_lon', 'face_lat')):
                return 'latlon', (ds.uxgrid.face_lon, ds.uxgrid.face_lat)

            if all(hasattr(ds.uxgrid, name) for name in ('face_x', 'face_y', 'face_z')):
                return 'xyz', (ds.uxgrid.face_x, ds.uxgrid.face_y, ds.uxgrid.face_z)

        if ('face_lon' in ds and 'face_lat' in ds) or (
            'face_lon' in ds.coords and 'face_lat' in ds.coords
        ):
            return 'latlon', (ds['face_lon'], ds['face_lat'])

        if ('face_x' in ds and 'face_y' in ds and 'face_z' in ds) or (
            'face_x' in ds.coords and 'face_y' in ds.coords and 'face_z' in ds.coords
        ):
            return 'xyz', (ds['face_x'], ds['face_y'], ds['face_z'])

        topology = cls._get_ugrid_topology(ds)
        if topology is not None:
            face_coordinates = topology.attrs.get('face_coordinates')
            if face_coordinates is None:
                raise ValueError('mesh topology variable must define face_coordinates')

            coord_names = face_coordinates.split()
            if len(coord_names) == 2:
                try:
                    return 'latlon', (ds[coord_names[0]], ds[coord_names[1]])
                except KeyError as err:
                    raise ValueError(
                        'mesh topology variable points to missing face coordinate variables'
                    ) from err

            if len(coord_names) == 3:
                try:
                    return 'xyz', (ds[coord_names[0]], ds[coord_names[1]], ds[coord_names[2]])
                except KeyError as err:
                    raise ValueError(
                        'mesh topology variable points to missing face coordinate variables'
                    ) from err

            raise ValueError('mesh topology variable must define two or three face_coordinates')

        raise ValueError(
            'dataset must include face_lon/face_lat, face_x/face_y/face_z, '
            'or UGRID face_coordinates'
        )

    @classmethod
    def _get_face_node_connectivity(cls, ds):
        """Return face-node connectivity and related metadata extracted from ds."""
        if hasattr(ds, 'uxgrid') and hasattr(ds.uxgrid, 'face_node_connectivity'):
            face_node_connectivity = ds.uxgrid.face_node_connectivity
            fill_value = getattr(face_node_connectivity, 'attrs', {}).get('_FillValue', -1)
            start_index = getattr(face_node_connectivity, 'attrs', {}).get('start_index', None)
            return face_node_connectivity, fill_value, start_index

        if 'face_node_connectivity' in ds:
            face_node_connectivity = ds['face_node_connectivity']
        else:
            topology = cls._get_ugrid_topology(ds)
            if topology is not None:
                connectivity_name = topology.attrs.get('face_node_connectivity')
                if connectivity_name is None:
                    raise ValueError('mesh topology variable must define face_node_connectivity')

                try:
                    face_node_connectivity = ds[connectivity_name]
                except KeyError as err:
                    raise ValueError(
                        'mesh topology variable points to missing face-node connectivity variable'
                    ) from err
            else:
                raise ValueError(
                    'dataset must include face_node_connectivity or UGRID face_node_connectivity metadata'
                )

        fill_value = getattr(face_node_connectivity, 'attrs', {}).get('_FillValue', -1)
        start_index = getattr(face_node_connectivity, 'attrs', {}).get('start_index', None)

        return face_node_connectivity, fill_value, start_index

    @staticmethod
    def _resolve_start_index(face_node_connectivity, fill_value, start_index, node_coords):
        """Resolve a reliable start_index from connectivity values and metadata.

        The returned value is either 0 or 1. If metadata is missing, the start index is
        inferred from the valid connectivity range. If metadata is present but
        inconsistent with the connectivity values, this function warns and falls back
        to the indexing convention implied by the values when possible.
        """

        conn = np.asarray(face_node_connectivity)
        valid = conn != fill_value
        valid_conn = conn[valid]

        if valid_conn.size == 0:
            raise ValueError('face_node_connectivity contains no valid entries')

        node_sizes = {np.asarray(coord).size for coord in node_coords}
        if len(node_sizes) != 1:
            raise ValueError('node coordinate arrays must have the same size')
        n_nodes = node_sizes.pop()

        min_idx = valid_conn.min()
        max_idx = valid_conn.max()

        fits_zero_based = min_idx >= 0 and max_idx < n_nodes
        fits_one_based = min_idx >= 1 and max_idx <= n_nodes

        if start_index is not None:
            start_index = int(start_index)

            if start_index not in (0, 1):
                raise ValueError('face_node_connectivity start_index must be 0 or 1')

            if start_index == 0 and fits_zero_based:
                return 0

            if start_index == 1 and fits_one_based:
                return 1

            if fits_zero_based and not fits_one_based:
                warnings.warn(
                    'face_node_connectivity start_index metadata is inconsistent with '
                    'the connectivity values; falling back to inferred start_index=0'
                )
                return 0

            if fits_one_based and not fits_zero_based:
                warnings.warn(
                    'face_node_connectivity start_index metadata is inconsistent with '
                    'the connectivity values; falling back to inferred start_index=1'
                )
                return 1

            raise ValueError(
                'face_node_connectivity start_index metadata is inconsistent with '
                'the connectivity values'
            )

        if fits_zero_based and not fits_one_based:
            return 0

        if fits_one_based and not fits_zero_based:
            return 1

        if fits_zero_based and fits_one_based:
            return 0 if min_idx == 0 else 1

        raise ValueError('face_node_connectivity contains out-of-range node indices')

    @staticmethod
    def _get_coord_dim_names(coords):
        """Return coordinate dimension names when coordinates are xarray objects."""
        first = coords[0]
        if hasattr(first, 'dims'):
            return first.dims
        return None

    @classmethod
    def from_xarray(cls, ds, mesh_location='face'):
        """
        Convert an xarray Dataset or dictionary to an :py:class:`ESMF.Mesh` object.

        The input may describe mesh coordinates explicitly using
        ``node_lon``/``node_lat``, ``face_lon``/``face_lat``, and
        ``face_node_connectivity`` variables, or through UGRID-style mesh topology
        metadata. For topology-driven discovery, the dataset must include a variable
        with ``cf_role="mesh_topology"`` and attributes pointing to
        ``node_coordinates``, ``face_coordinates``, and ``face_node_connectivity``.

        Both spherical lon/lat coordinates and Cartesian xyz coordinates are
        supported. Homogeneous coordinate modes are required: node and face
        coordinates must both be lon/lat or both be xyz. The face-node connectivity
        array may define ``_FillValue`` for padded entries and ``start_index`` for
        0-based or 1-based indexing.

        ``mesh_location`` controls the location of the data field represented by the
        returned shape and dimension names. Face-centered data uses mesh elements and
        returns a shape of ``(1, n_face)``. Node-centered data uses mesh nodes and
        returns a shape of ``(1, n_node)``.

        Parameters
        ----------
        ds : xarray Dataset or dict-like
            Dataset containing mesh coordinates and face-node connectivity.
        mesh_location : {face', 'element', 'node', 'auto'}, optional
            Location of the data field on the mesh. ``'face'`` and ``'element'`` are
            equivalent and refer to mesh elements. Defaults to ``'auto'``, which
            tries to guess it from the dataset.

        Returns
        -------
        mesh
            ESMF.Mesh object.
        shape
            Mesh shape at ``mesh_location`` as ``(1, n_face)`` or ``(1, n_node)``.
        dim_names
            Dimension names of the coordinates at ``mesh_location``.
        """
        if mesh_location is None or mesh_location == 'auto':
            mesh_location = cls._infer_mesh_location(ds)
        else:
            mesh_location = cls._normalize_mesh_location(mesh_location)
        node_coord_type, node_coords = cls._get_node_coords(ds)
        face_coord_type, face_coords = cls._get_face_coords(ds)
        face_node_connectivity, fill_value, start_index = cls._get_face_node_connectivity(ds)
        start_index = cls._resolve_start_index(
            face_node_connectivity,
            fill_value,
            start_index,
            node_coords,
        )
        location_coords = node_coords if mesh_location == 'node' else face_coords
        dim_names = cls._get_coord_dim_names(location_coords)

        if node_coord_type == 'latlon' and face_coord_type == 'latlon':
            node_lon, node_lat = node_coords
            face_lon, face_lat = face_coords

            mesh = cls.from_ugrid(
                np.asarray(node_lon),
                np.asarray(node_lat),
                np.asarray(face_node_connectivity),
                np.asarray(face_lon),
                np.asarray(face_lat),
                fill_value=fill_value,
                start_index=start_index,
            )

        elif node_coord_type == 'xyz' and face_coord_type == 'xyz':
            node_x, node_y, node_z = node_coords
            face_x, face_y, face_z = face_coords

            mesh = cls.from_ugrid_xyz(
                np.asarray(node_x),
                np.asarray(node_y),
                np.asarray(node_z),
                np.asarray(face_node_connectivity),
                np.asarray(face_x),
                np.asarray(face_y),
                np.asarray(face_z),
                fill_value=fill_value,
                start_index=start_index,
            )

        else:
            raise ValueError(
                'mesh input currently supports only homogeneous lat/lon or xyz node and face coordinates'
            )

        mesh.mesh_location = cls._normalize_mesh_loc(mesh_location)
        return mesh, dim_names

    @staticmethod
    def _lonlat_to_xyz(lon_deg, lat_deg):
        lon = np.radians(lon_deg)
        lat = np.radians(lat_deg)
        x = np.cos(lat) * np.cos(lon)
        y = np.cos(lat) * np.sin(lon)
        z = np.sin(lat)
        return x, y, z

    @staticmethod
    def _normalize_mesh_loc(mesh_loc):
        """Return an ESMF mesh location from a string or MeshLoc value."""
        if mesh_loc in (ESMF.MeshLoc.ELEMENT, ESMF.MeshLoc.NODE):
            return mesh_loc

        if isinstance(mesh_loc, str):
            mesh_loc = mesh_loc.lower()
            if mesh_loc in ('face', 'element'):
                return ESMF.MeshLoc.ELEMENT
            if mesh_loc == 'node':
                return ESMF.MeshLoc.NODE

        raise ValueError("mesh_loc must be one of 'face', 'element', or 'node'")

    @classmethod
    def from_ugrid(
        cls,
        node_lon,
        node_lat,
        face_node_connectivity,
        face_lon,
        face_lat,
        fill_value=None,
        start_index=None,
    ):
        """
        Create an ESMF.Mesh from UGRID-style lon/lat mesh coordinates.

        Parameters
        ----------
        node_lon, node_lat : array-like
            One-dimensional longitude and latitude coordinates of mesh nodes.
        face_node_connectivity : array-like
            Two-dimensional integer array with shape ``(n_face, n_max_face_nodes)``
            mapping each face to its corner nodes.
        face_lon, face_lat : array-like
            One-dimensional longitude and latitude coordinates of face centers.
        fill_value : int, optional
            Fill value used for padded connectivity entries. Defaults to ``-1``.
        start_index : {0, 1}, optional
            Index offset used by ``face_node_connectivity``. If omitted, the offset
            is inferred from the connectivity values.

        Returns
        -------
        mesh
            ESMF.Mesh object.

        Notes
        -----
        Longitude and latitude coordinates are converted to Cartesian coordinates on
        the unit sphere before constructing the ESMF mesh. The input face-node
        ordering is preserved.
        """

        node_lon = np.asarray(node_lon, dtype=np.float64)
        node_lat = np.asarray(node_lat, dtype=np.float64)
        face_node_connectivity = np.asarray(face_node_connectivity, dtype=np.int64)
        face_lon = np.asarray(face_lon, dtype=np.float64)
        face_lat = np.asarray(face_lat, dtype=np.float64)

        if node_lon.ndim != 1 or node_lat.ndim != 1:
            raise ValueError('node_lon and node_lat must be 1D')
        if node_lon.shape != node_lat.shape:
            raise ValueError('node_lon and node_lat must have the same shape')
        if face_node_connectivity.ndim != 2:
            raise ValueError('face_node_connectivity must be 2D')
        if face_lon.ndim != 1 or face_lat.ndim != 1:
            raise ValueError('face_lon and face_lat must be 1D')
        if face_lon.shape != face_lat.shape:
            raise ValueError('face_lon and face_lat must have the same shape')
        if face_lon.size != face_node_connectivity.shape[0]:
            raise ValueError('face coordinates must match number of faces')

        if fill_value is None:
            fill_value = -1

        valid = face_node_connectivity != fill_value
        n_nodes_per_face = valid.sum(axis=1).astype(np.int32)

        if np.any(n_nodes_per_face < 3):
            raise ValueError('each face must contain at least 3 valid nodes')

        conn = face_node_connectivity.copy()

        if start_index is None:
            valid_conn = conn[valid]
            if valid_conn.size == 0:
                raise ValueError('face_node_connectivity contains no valid entries')
            start_index = 0 if valid_conn.min() == 0 else 1

        conn[valid] = conn[valid] - start_index

        if conn[valid].min() < 0 or conn[valid].max() >= node_lon.size:
            raise ValueError('face_node_connectivity contains out-of-range node indices')

        node_x, node_y, node_z = cls._lonlat_to_xyz(node_lon, node_lat)
        face_x, face_y, face_z = cls._lonlat_to_xyz(face_lon, face_lat)

        mesh = cls(parametric_dim=2, spatial_dim=3)

        num_node = node_lon.size
        node_ids = np.arange(1, num_node + 1, dtype=np.int32)
        node_coords = np.column_stack((node_x, node_y, node_z)).ravel()
        node_owners = np.zeros(num_node, dtype=np.int32)

        mesh.add_nodes(num_node, node_ids, node_coords, node_owners)

        elem_count = face_node_connectivity.shape[0]
        elem_ids = np.arange(1, elem_count + 1, dtype=np.int32)
        elem_types = n_nodes_per_face.astype(np.int32)

        flat_conn = []
        for row, n in zip(conn, n_nodes_per_face):
            flat_conn.extend(np.asarray(row[:n], dtype=np.int32).tolist())

        elem_conn = np.asarray(flat_conn, dtype=np.int32)
        elem_coords = np.column_stack((face_x, face_y, face_z)).ravel()

        mesh.add_elements(
            elem_count,
            elem_ids,
            elem_types,
            elem_conn,
            element_coords=elem_coords,
        )

        return mesh

    @classmethod
    def from_ugrid_xyz(
        cls,
        node_x,
        node_y,
        node_z,
        face_node_connectivity,
        face_x,
        face_y,
        face_z,
        fill_value=None,
        start_index=None,
    ):
        """
        Create an ESMF.Mesh from UGRID-style Cartesian mesh coordinates.

        Parameters
        ----------
        node_x, node_y, node_z : array-like
            One-dimensional Cartesian coordinates of mesh nodes.
        face_node_connectivity : array-like
            Two-dimensional integer array with shape ``(n_face, n_max_face_nodes)``
            mapping each face to its corner nodes.
        face_x, face_y, face_z : array-like
            One-dimensional Cartesian coordinates of face centers.
        fill_value : int, optional
            Fill value used for padded connectivity entries. Defaults to ``-1``.
        start_index : {0, 1}, optional
            Index offset used by ``face_node_connectivity``. If omitted, the offset
            is inferred from the connectivity values.

        Returns
        -------
        mesh
            ESMF.Mesh object.

        Notes
        -----
        The input face-node ordering is preserved.
        """

        node_x = np.asarray(node_x, dtype=np.float64)
        node_y = np.asarray(node_y, dtype=np.float64)
        node_z = np.asarray(node_z, dtype=np.float64)
        face_node_connectivity = np.asarray(face_node_connectivity, dtype=np.int64)
        face_x = np.asarray(face_x, dtype=np.float64)
        face_y = np.asarray(face_y, dtype=np.float64)
        face_z = np.asarray(face_z, dtype=np.float64)

        if node_x.ndim != 1 or node_y.ndim != 1 or node_z.ndim != 1:
            raise ValueError('node_x, node_y, and node_z must be 1D')
        if not (node_x.shape == node_y.shape == node_z.shape):
            raise ValueError('node_x, node_y, and node_z must have the same shape')
        if face_node_connectivity.ndim != 2:
            raise ValueError('face_node_connectivity must be 2D')
        if face_x.ndim != 1 or face_y.ndim != 1 or face_z.ndim != 1:
            raise ValueError('face_x, face_y, and face_z must be 1D')
        if not (face_x.shape == face_y.shape == face_z.shape):
            raise ValueError('face_x, face_y, and face_z must have the same shape')
        if face_x.size != face_node_connectivity.shape[0]:
            raise ValueError('face coordinates must match number of faces')

        if fill_value is None:
            fill_value = -1

        valid = face_node_connectivity != fill_value
        n_nodes_per_face = valid.sum(axis=1).astype(np.int32)

        if np.any(n_nodes_per_face < 3):
            raise ValueError('each face must contain at least 3 valid nodes')

        conn = face_node_connectivity.copy()

        if start_index is None:
            valid_conn = conn[valid]
            if valid_conn.size == 0:
                raise ValueError('face_node_connectivity contains no valid entries')
            start_index = 0 if valid_conn.min() == 0 else 1

        conn[valid] = conn[valid] - start_index

        if conn[valid].min() < 0 or conn[valid].max() >= node_x.size:
            raise ValueError('face_node_connectivity contains out-of-range node indices')

        mesh = cls(parametric_dim=2, spatial_dim=3)

        num_node = node_x.size
        node_ids = np.arange(1, num_node + 1, dtype=np.int32)
        node_coords = np.column_stack((node_x, node_y, node_z)).ravel()
        node_owners = np.zeros(num_node, dtype=np.int32)

        mesh.add_nodes(num_node, node_ids, node_coords, node_owners)

        elem_count = face_node_connectivity.shape[0]
        elem_ids = np.arange(1, elem_count + 1, dtype=np.int32)
        elem_types = n_nodes_per_face.astype(np.int32)

        flat_conn = []
        for row, n in zip(conn, n_nodes_per_face):
            flat_conn.extend(np.asarray(row[:n], dtype=np.int32).tolist())

        elem_conn = np.asarray(flat_conn, dtype=np.int32)
        elem_coords = np.column_stack((face_x, face_y, face_z)).ravel()

        mesh.add_elements(
            elem_count,
            elem_ids,
            elem_types,
            elem_conn,
            element_coords=elem_coords,
        )

        return mesh

    @staticmethod
    def _flatten_poly_list(polys):
        """Iterator flattening MultiPolygons."""
        for i, poly in enumerate(polys):
            if isinstance(poly, MultiPolygon):
                for sub_poly in poly.geoms:
                    yield (i, sub_poly)
            else:
                yield (i, poly)

    @classmethod
    def _split_polygons_and_holes(cls, polys):
        """Split the exterior boundaries and the holes for a list of polygons.

        If MultiPolygons are encountered in the list, they are flattened out
        in their constituents.

        Parameters
        ----------
        polys : Sequence of shapely Polygons or MultiPolygons

        Returns
        -------
        exteriors : list of Polygons
            The polygons without any holes
        holes : list of Polygons
            Holes of the polygons as polygons
        i_ext : list of integers
           The index in `polys` of each polygon in `exteriors`.
        i_hol : list of integers
           The index in `polys` of the owner of each hole in `holes`.
        """
        exteriors = []
        holes = []
        i_ext = []
        i_hol = []
        for i, poly in cls._flatten_poly_list(polys):
            exteriors.append(Polygon(poly.exterior))
            i_ext.append(i)
            holes.extend(map(Polygon, poly.interiors))
            i_hol.extend([i] * len(poly.interiors))

        return exteriors, holes, i_ext, i_hol

    @classmethod
    def from_polygons(cls, polys, element_coords='centroid'):
        """
        Create an :py:class:`ESMF.Mesh` object from a list of polygons.

        All exterior ring points are added to the mesh as nodes and each polygon
        is added as an element, with the polygon centroid as the element's coordinates.

        Parameters
        ----------
        polys : sequence of shapely Polygon
           Polygons shouldn't have any holes.
        element_coords : array or "centroid", optional
            If "centroid", the polygon centroids will be used (default)
            If an array of shape (len(polys), 2) : the element coordinates of the mesh.
            If None, the Mesh's elements will not have coordinates.

        Returns
        -------
        mesh : ESMF.Mesh
            A mesh where each polygon is represented as an Element.
        """
        node_num = sum(len(e.exterior.coords) - 1 for e in polys)
        elem_num = len(polys)

        # Pre alloc arrays. Special structure for coords makes the code faster.
        crd_dt = np.dtype([('x', np.float32), ('y', np.float32)])
        node_coords = np.empty(node_num, dtype=crd_dt)
        node_coords[:] = (np.nan, np.nan)  # Fill with impossible values

        element_types = np.empty(elem_num, dtype=np.uint32)
        element_conn = np.empty(node_num, dtype=np.uint32)

        # Flag for centroid calculation
        calc_centroid = isinstance(element_coords, str) and element_coords == 'centroid'
        if calc_centroid:
            element_coords = np.empty(elem_num, dtype=crd_dt)

        inode = 0
        iconn = 0
        for ipoly, poly in enumerate(polys):
            ring = poly.exterior
            if calc_centroid:
                element_coords[ipoly] = poly.centroid.coords[0]
            element_types[ipoly] = len(ring.coords) - 1
            for coord in ring.coords[:-1] if ring.is_ccw else ring.coords[:0:-1]:
                crd = np.asarray(coord, dtype=crd_dt)  # Cast so we can compare
                node_index = np.where(node_coords == crd)[0]
                if node_index.size == 0:  # New node
                    node_coords[inode] = crd
                    element_conn[iconn] = inode
                    inode += 1
                else:  # Node already exists
                    element_conn[iconn] = node_index[0]
                iconn += 1

        node_num = inode  # With duplicate nodes, inode < node_num

        mesh = cls(2, 2, coord_sys=ESMF.CoordSys.SPH_DEG)
        mesh.add_nodes(
            node_num,
            np.arange(node_num) + 1,
            nprec.structured_to_unstructured(node_coords[:node_num]).ravel(),
            np.zeros(node_num),
        )

        if calc_centroid:
            element_coords = nprec.structured_to_unstructured(element_coords)
        if element_coords is not None:
            element_coords = element_coords.ravel()

        try:
            mesh.add_elements(
                elem_num,
                np.arange(elem_num) + 1,
                element_types,
                element_conn,
                element_coords=element_coords,
            )
        except ValueError as err:
            raise ValueError(
                'ESMF failed to create the Mesh, this usually happen when some polygons are invalid (test with `poly.is_valid`)'
            ) from err

        return mesh

    def get_shape(self, loc=None):
        """Return the shape of the Mesh at the specified mesh location.

        Parameters
        ----------
        loc : {'face', 'element', 'node'} or ESMF.MeshLoc, optional
            Mesh location used to determine the horizontal size. ``'face'`` and
            ``'element'`` refer to mesh elements. Defaults to property ``mesh_location``.
        """
        loc = self._normalize_mesh_loc(loc or self.mesh_location)
        return (self.size[loc], 1)
