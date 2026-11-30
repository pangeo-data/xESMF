Current limitations
===================

.. _irregular_meshes-label:

Irregular meshes
----------------

ESMPy is actually able to deal with general irregular meshes
(`example <http://www.earthsystemmodeling.org/esmf_releases/
last_built/esmpy_doc/html/examples.html#create-a-5-element-mesh>`_),
but designing an elegant front-end for that is very challenging.
Plain 2D arrays cannot describe irregular meshes.
There needs to be additional information for connectivity, as suggested by
`UGRID Conventions <http://ugrid-conventions.github.io/ugrid-conventions/>`_.

xESMF supports quadrilateral grids and has limited support of
triangular or hexagonal meshes. xESMF also supports complex polygonal
meshes, but only in the context of regional averaging.

xarray's data model, although powerful, can only describe quadrilateral grids
(including multi-tile quadrilateral grids like the cubed-sphere).
If there is an elegant data model in Python for irregular meshes, interfacing
with ESMPy should not be very difficult. Pull requests along these lines are welcome.


Vector regridding
-----------------

Like almost all regridding packages, xESMF assumes scalar fields.
The most common way to remap winds is to rotate/re-decompose the
wind components (U and V) to the new direction,
and then regrid each component individually using a scalar regridding function.

Exact conservation of vector properities (like divergence and vorticity)
is beyond the scope of almost all regridding packages.
Using bilinear algorithm on each component should lead to OK results in most cases.


Which areas does conservative regridding conserve?
--------------------------------------------------

ESMF joins cell corners with great circles, and the ``conservative`` weights conserve integrals
in the areas of those polygons, which :py:func:`xesmf.util.cell_area` returns.
On grids whose cell edges are great circles, such as gnomonic cubed spheres, these are the true cell areas.
The north and south edges of a latitude-longitude cell are latitude circles instead,
so for a cell of width :math:`\Delta\lambda` (radians) at latitude :math:`\varphi`, ESMF's area :math:`A_E`
differs from the true area :math:`A` by

.. math::

    \epsilon = \frac{A_E - A}{A} \approx \frac{\Delta\lambda^2}{12} \left(\cos^2\varphi - 2 \sin^2\varphi\right),

which is positive equatorward of 35° and negative poleward of it:
from :math:`-5.1 \times 10^{-5}` to :math:`+2.5 \times 10^{-5}` at 1°,
and from :math:`-1.3 \times 10^{-3}` to :math:`+6.3 \times 10^{-4}` on a 5° × 4° grid.
Constants are preserved, but an integral computed with true cell areas, such as the total of an emission flux,
can change by up to the coarser grid's :math:`\epsilon`:
by :math:`7.6 \times 10^{-4}` for one 1° cell regridded onto a 5° × 4° grid (:issue:`499`).

To conserve true-area integrals, rescale both sides by the ratio of true to ESMF area
(here for latitude-longitude grids with ``lon_b`` and ``lat_b`` of shape ``(ny + 1, nx + 1)``;
on a grid with great-circle edges the ratio is 1):

.. code-block:: python

    def latlon_area(ds, R=6371.0):  # true cell areas in km²
        dlon = np.deg2rad(np.diff(ds["lon_b"].values[0]))
        dsin = np.diff(np.sin(np.deg2rad(ds["lat_b"].values[:, 0])))
        return R**2 * dsin[:, None] * dlon[None, :]


    r_in = latlon_area(ds_in) / xe.util.cell_area(ds_in, earth_radius=6371.0).values
    r_out = latlon_area(ds_out) / xe.util.cell_area(ds_out, earth_radius=6371.0).values
    out = regridder(field * r_in) / r_out

A constant field then comes out off by the output grid's :math:`\epsilon`.
To conserve both, use weights computed with latitude-circle edges, such as those from CDO's ``gencon``
(``cdo gencon,grid_out.nc grid_in.nc weights.nc``, with the grids of ``ds_out`` and ``ds_in``
in the same ``(y, x)`` order), and pass them to the regridder:

.. code-block:: python

    import sparse

    w = xr.open_dataset("weights.nc")
    weights = sparse.COO(
        [w.dst_address.values - 1, w.src_address.values - 1],
        w.remap_matrix.values[:, 0],
        shape=(w.sizes["dst_grid_size"], w.sizes["src_grid_size"]),
    )
    regridder = xe.Regridder(ds_in, ds_out, "conservative", weights=weights)
