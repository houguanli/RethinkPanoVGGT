"""Configurable Muon momentum and NS adapters for the supplied optimizer."""

__version__ = "0.2.2"


def __getattr__(name):
    if name == "MuonRuntime":
        from .runtime import MuonRuntime
        return MuonRuntime
    if name == "OptimizerStateMixin":
        from .checkpoint import OptimizerStateMixin
        return OptimizerStateMixin
    raise AttributeError(name)
