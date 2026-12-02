"""Code-generation targets.

EasyASC's front end (``@kernel`` / ``@vf`` and the DSL ops) produces one
instruction stream. A *target* turns that stream into something runnable:

  * ``ascendc`` — AscendC/CCE C++ sources, the original and default backend
  * ``pypto``   — PyPTO Pro (planned)

Target-neutral passes over the instruction stream live in ``easyasc.lowering``
so that no target has to import another one to reach them.

Not to be confused with the *device* facades ``easyasc.a2`` / ``easyasc.a5`` /
``easyasc.a5pr``, which the docs also call targets. Those pick the silicon; the
ones here pick the backend that writes code for it. The two are independent —
AscendC and PyPTO Pro both run on a 950 — except that a target may report a
smaller usable capacity than the device has, because its framework reserves
some (see ``ResourceLimits``).
"""
