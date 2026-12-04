try:
    from . import curayrope as _extension
except ImportError:
    _extension = None


def apply_rope(tokens, cosine, sine, inverse=False, split_half=False):
    if _extension is None:
        raise ImportError("CuRayRoPE has not been compiled")
    return _extension.apply_rope(tokens, cosine, sine, inverse, split_half)
