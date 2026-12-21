import warnings

from xesmf.testing import simple_tripolar_grid, wave_smooth  # noqa

warnings.warn(
    'Module xesmf.data was merged into xesmf.testing and will be removed in a future release, please update your code.',
    FutureWarning,
)
