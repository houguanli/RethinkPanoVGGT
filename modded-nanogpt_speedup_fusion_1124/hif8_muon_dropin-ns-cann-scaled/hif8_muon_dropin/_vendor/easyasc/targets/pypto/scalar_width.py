"""Compile PyPTO Pro's scalar temporaries at the width the kernel was written in.

``pl.min`` and ``pl.max`` are declared ``Scalar -> Scalar`` with no dtype, so the
CCE backend casts both operands to ``int64_t``; ``auto`` then carries 64 bits
through every value derived from them, including per-row divisions. An EasyASC
kernel is written in int32 -- the carry-split recurrences exist precisely to stay
in 32 bits -- and its AscendC build is ``int`` throughout. On ResizeBilinear the
generated CCE held 235 ``(int64_t)`` casts against the AscendC build's 0, and the
H-patch row loop ran 8x slower for it.

The width cannot be fixed where it is introduced: pypto exposes no scalar dtype,
no scalar cast, and no dtype argument on ``pl.min`` / ``pl.max``. What is
available is the seam between codegen and bisheng, so this pass rewrites the
generated source there.

Narrowing blindly is not safe: the same widening covers the element offset that
ends up in ``x_ptr + off``, and ResizeBilinear's hidden set peaks near 1.07e9
elements -- half of what int32 holds. So the pass seeds on the GM pointer
expressions, keeps every ``auto`` definition that reaches one at 64 bits, and
narrows the rest.

Measured on a 950PR runner 2026-08-14, ResizeBilinear public, same runner:
67.75 (as generated) -> 76.20 (this pass) against 81.79 for the AscendC build;
device time 5353 us -> 2166 us; outputs bit-identical on all 20 public cases.

Use it from any consumer of the bridge::

    from easyasc.targets.pypto import scalar_width
    scalar_width.install()      # before the first kernel compiles

A consumer that must stay self-contained -- a submission package that runs where
EasyASC is not installed -- can embed ``scalar_width.SOURCE`` as a module of its
own instead of importing this one.
"""

import re

_SCALAR_DEF = re.compile(r"^\s*auto (\w+) = (.*);\s*$")
_IDENT = re.compile(r"\b[A-Za-z_]\w*\b")
_GM_PTR = re.compile(r"_ptr\s*[+,)]")


def narrow_scalars(source):
    """Retype int64 scalar temporaries to int32, sparing the GM offset chain."""
    lines = source.split("\n")
    defs = {}
    for line in lines:
        match = _SCALAR_DEF.match(line)
        if match:
            defs[match.group(1)] = match.group(2)

    wide, work = set(), []
    for line in lines:
        if _GM_PTR.search(line):
            work.extend(_IDENT.findall(line))
    while work:
        name = work.pop()
        if name in wide or name not in defs:
            continue
        wide.add(name)
        work.extend(_IDENT.findall(defs[name]))

    out = []
    for line in lines:
        match = _SCALAR_DEF.match(line)
        keep = (match is not None and match.group(1) in wide) or _GM_PTR.search(line)
        out.append(line if keep else line.replace("(int64_t)", "(int32_t)"))
    return "\n".join(out)


def install():
    """Run ``narrow_scalars`` on every kernel pypto generates from now on.

    Idempotent, and a no-op on a pypto build without that seam -- the kernel
    still runs, just wider.
    """
    import importlib
    from pathlib import Path
    try:
        jit = importlib.import_module("pypto_pro.runtime.jit")
        if getattr(jit, "_easyasc_narrowed", False):
            return False
        original = jit._write_codegen_artifacts

        def _write_narrowed(result):
            original(result)
            source = Path(result.build_dir, "kernel.cpp")
            source.write_text(narrow_scalars(source.read_text()), encoding="utf-8")

        jit._write_codegen_artifacts = _write_narrowed
        jit._easyasc_narrowed = True
        return True
    except Exception:
        return False


def _source():
    """This module's own text, for embedding in a self-contained package."""
    import pathlib
    return pathlib.Path(__file__).read_text(encoding="utf-8")


try:
    SOURCE = _source()
except (NameError, OSError):
    # An embedded copy has no file of its own to read, and does not need one.
    SOURCE = ""
