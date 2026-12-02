from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DeviceProfile:
    device_type: str
    family: str
    core_num: int
    vec_num: int
    compile_unit: str
    debug_chipset: str
    npu_arch: str


_DEVICE_PROFILES: Dict[str, DeviceProfile] = {
    "b1": DeviceProfile("b1", "a2", 24, 48, "ascend910b", "Ascend910B1", "dav-2201"),
    "b2": DeviceProfile("b2", "a2", 24, 48, "ascend910b", "Ascend910B2", "dav-2201"),
    "b3": DeviceProfile("b3", "a2", 20, 40, "ascend910b", "Ascend910B3", "dav-2201"),
    "b4": DeviceProfile("b4", "a2", 20, 40, "ascend910b", "Ascend910B4", "dav-2201"),
    "a3": DeviceProfile("a3", "a2", 20, 40, "ascend910_93", "Ascend910_9362", "dav-2201"),
    "950": DeviceProfile("950", "a5", 32, 64, "ascend950", "Ascend950", "dav-3510"),
    "950pr": DeviceProfile("950pr", "a5", 28, 56, "ascend950", "Ascend950PR_9589", "dav-3510"),
}


def normalize_device_type(device_type: object) -> str:
    return str(device_type).lower()


def get_device_profile(device_type: object) -> DeviceProfile:
    lowered = normalize_device_type(device_type)
    try:
        return _DEVICE_PROFILES[lowered]
    except KeyError as exc:
        raise ValueError("Unsupported device_type: " + lowered) from exc


def is_b_series(device_type: object) -> bool:
    lowered = normalize_device_type(device_type)
    return lowered.startswith("b")


def is_c220_family(device_type: object) -> bool:
    lowered = normalize_device_type(device_type)
    return lowered.startswith("b") or lowered == "a3"


def is_a5_family(device_type: object) -> bool:
    return normalize_device_type(device_type) in ("950", "950pr")


def core_num_for(device_type: object) -> int:
    return get_device_profile(device_type).core_num


def vec_num_for(device_type: object) -> int:
    return get_device_profile(device_type).vec_num


def compile_unit_for(device_type: object) -> str:
    return get_device_profile(device_type).compile_unit


def debug_chipset_for(device_type: object) -> str:
    return get_device_profile(device_type).debug_chipset


def npu_arch_for(device_type: object) -> str:
    """Bisheng ``--npu-arch`` identifier, as used by a direct ``<<<>>>`` launch build.

    This is the AICore micro-architecture the compiler targets, not the SoC name:
    910B and 910_93 share ``dav-2201`` (c220), the 950 family is ``dav-3510`` (c310).
    """
    return get_device_profile(device_type).npu_arch
