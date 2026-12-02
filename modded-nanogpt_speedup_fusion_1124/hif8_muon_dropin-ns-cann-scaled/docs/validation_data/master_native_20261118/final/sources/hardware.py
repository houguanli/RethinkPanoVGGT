"""Explicit build profiles; querying a profile never selects an NPU device."""

from functools import lru_cache
import os
import re
import subprocess

PROFILES = {
    "a5": {"api": "easyasc.a5", "device_type": "950", "cube_cores": 32, "vector_cores": 64},
    "a5pr": {"api": "easyasc.a5pr", "device_type": "950pr", "cube_cores": 28, "vector_cores": 56},
}


def target_from_name(name):
    value = str(name).lower().replace(" ", "")
    if "950pr" in value:
        return "a5pr"
    if "950dt" in value or re.search(r"(?:ascend)?950(?:_|$)", value):
        return "a5"
    raise ValueError("unrecognized Muon kernel device: {!r}; expected Ascend950/950DT or 950PR".format(name))


def build_target(value=None):
    value = value or os.getenv("HIF8_MUON_TARGET", "auto")
    if value in PROFILES:
        return value
    if value != "auto":
        raise ValueError("target must be auto, a5 or a5pr")
    try:
        result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("cannot determine build profile without npu-smi; specify --target a5 or --target a5pr") from error
    names = re.findall(r"\|\s*\d+\s*\|\s*(Ascend950[^|\s]*)", result.stdout)
    targets = {target_from_name(name) for name in names}
    if len(targets) != 1:
        raise RuntimeError("mixed/unknown chip profiles; select --target a5 or --target a5pr explicitly")
    return targets.pop()


@lru_cache(maxsize=16)
def runtime_device(device_index):
    import torch
    # Called only with an already-existing gradient on this device. Builds and
    # doctor do not call this function or accidentally initialize physical NPU0.
    name = torch.npu.get_device_name(device_index)
    target = target_from_name(name)
    selected = os.getenv("HIF8_MUON_TARGET", "auto")
    if selected not in {"auto", target}:
        raise RuntimeError("HIF8_MUON_TARGET={} disagrees with actual device {} ({})".format(selected, name, target))
    return {"name": name, "target": target}
