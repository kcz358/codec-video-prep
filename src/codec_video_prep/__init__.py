"""Codec-aware video preprocessing for training and inference."""

from .config import PreinferConfig

__all__ = [
    "InMemoryPreinferResult",
    "PreinferConfig",
    "PreinferResult",
    "run_preinfer",
    "run_preinfer_memory",
]


def run_preinfer(*args, **kwargs):
    from .api import run_preinfer as _run_preinfer

    return _run_preinfer(*args, **kwargs)


def run_preinfer_memory(*args, **kwargs):
    from .api import run_preinfer_memory as _run_preinfer_memory

    return _run_preinfer_memory(*args, **kwargs)


def __getattr__(name):
    if name in {"InMemoryPreinferResult", "PreinferResult"}:
        from .api import InMemoryPreinferResult, PreinferResult

        return {
            "InMemoryPreinferResult": InMemoryPreinferResult,
            "PreinferResult": PreinferResult,
        }[name]
    raise AttributeError(name)
