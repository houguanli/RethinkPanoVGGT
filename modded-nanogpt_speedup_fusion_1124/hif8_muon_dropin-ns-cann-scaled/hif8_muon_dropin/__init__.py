"""Configurable Muon momentum and NS adapters for the supplied optimizer."""

__version__ = "0.2.4"


def __getattr__(name):
    if name == "DelayedScaleSchedule":
        from .delayed_scaling import DelayedScaleSchedule
        return DelayedScaleSchedule
    if name == "MuonRuntime":
        from .runtime import MuonRuntime
        return MuonRuntime
    if name == "OptimizerStateMixin":
        from .checkpoint import OptimizerStateMixin
        return OptimizerStateMixin
    if name in {"MasterCodec", "MasterState", "choose_scale", "scale_from_amax"}:
        from . import master_codec
        return getattr(master_codec, name)
    raise AttributeError(name)
