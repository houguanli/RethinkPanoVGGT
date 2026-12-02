"""Build-process-only EasyASC facade, selected before kernel tracing."""

import os as _os

_target = _os.environ.get("_HIF8_MUON_COMPILE_TARGET")
if _target == "a5":
    from easyasc.a5 import *
elif _target == "a5pr":
    from easyasc.a5pr import *
else:
    raise RuntimeError("select the kernel profile through hif8_muon_dropin.build or simulate")
