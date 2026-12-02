"""What C++ standard the host compiler that builds a torch extension will accept.

torch's ``BuildExtension`` appends ``-std=c++20`` unless the caller already passed a
``-std=`` flag, and a host g++ older than 10 rejects the spelling outright. The
generated ``setup.py`` files therefore pass an explicit flag, and this is where the
choice is made - in the parent process, so the generated script does not have to be
able to import ``easyasc`` from its own working directory.
"""

import subprocess
import sysconfig
from typing import List, Optional

# Newest first: torch is built with C++17 as its floor, so anything from this list
# links against the same headers; the point of the probe is only to avoid handing
# the compiler a spelling it does not know.
_CANDIDATE_STANDARDS = ("c++20", "c++17")

_cached_flag: Optional[str] = None


def _host_cxx() -> List[str]:
    configured = sysconfig.get_config_var("CXX")
    if configured:
        return configured.split()
    return ["c++"]


def cxx_std_flag() -> str:
    """``-std=`` flag for the newest standard the host C++ compiler accepts."""
    global _cached_flag
    if _cached_flag is not None:
        return _cached_flag
    compiler = _host_cxx()
    for standard in _CANDIDATE_STANDARDS:
        try:
            probe = subprocess.run(
                compiler + [f"-std={standard}", "-E", "-x", "c++", "-"],
                input="", capture_output=True, text=True,
            )
        except OSError:
            break
        if probe.returncode == 0:
            _cached_flag = f"-std={standard}"
            return _cached_flag
    # Nothing probed cleanly (no compiler on PATH, say). C++17 is torch's floor and
    # the failure will be reported by the build itself, with its own error text.
    _cached_flag = "-std=c++17"
    return _cached_flag
