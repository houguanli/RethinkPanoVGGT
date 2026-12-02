"""Cache the supplied momentum adapter's runtime getter during initialization."""

from functools import lru_cache


def cache_codec_getter(adapter):
    getter = getattr(adapter, "_get_fused_codec", None)
    if not callable(getter):
        raise TypeError("pass the momentum module that defines _get_fused_codec")
    if not hasattr(getter, "cache_info"):
        getter = lru_cache(maxsize=16)(getter)
        adapter._get_fused_codec = getter
    return getter
