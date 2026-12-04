try:
    from . import cugray as _extension
except ImportError:
    _extension = None


def ray_angles(rays):
    if _extension is None:
        raise ImportError("CuGRay has not been compiled")
    return _extension.ray_angles(rays)
