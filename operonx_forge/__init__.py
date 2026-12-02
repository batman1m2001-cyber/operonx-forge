"""operonx-forge: your training code on rented GPUs, its outputs in a registry. See FORGE_PLAN.md.

Imports are lazy so that apps can use `operonx_forge.client` (httpx only) without the training stack."""

__all__ = ["Forge", "RunInfo", "RunPlan"]
__version__ = "0.1.0"


def __getattr__(name):
    if name in __all__:
        from . import core
        return getattr(core, name)
    raise AttributeError(name)
