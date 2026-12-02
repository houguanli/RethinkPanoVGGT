# Companding research candidates

None is an accepted production replacement or selected by production config.

- `lut_proto.py`: replace the existing BF16-rounded inverse power by a table.
  `inverse_reference` populates the table on the NPU using the original VF math.
  `inverse_lookup` permits exhaustive NPU finite-BF16 comparison before using the
  fused candidate. Gather index units must be verified on small safe indices
  before full-range calls. `shift_bits` is 16 for element indices, 14 for byte
  indices; choosing the wrong one at full range can read beyond the table.
- `build_probe.py`: target-SDK compilation with CPU shape metadata, no numerical
  reference and no NPU execution. The 950PR/CANN9.2 version compiled and its
  separate NPU validator passed the checks below; A5 and training are unvalidated.
- `validate_probe.py`: on 950PR, all 65,280 finite positive/negative BF16 bit
  patterns matched bitwise, and q/scale/NS input matched at 13 checkpoints over
  500 steps. The candidate did not accelerate the raw producer (4.4628 versus
  4.4526 ms on the same card). CPU-fallback input preparation from an exploratory
  run was replaced and excluded from the formal report. All formal construction
  and numerical references run on the NPU. Host wall starts after eviction.
- `rotation_reference.py`: existing-matmul reference for rotated-coordinate
  Muon. It changes the quantizer; it is not scalar gamma companding. Requires a
  fresh state and the same rotation per experiment, with FP32 rotation control
  and HF32 disabled. No checkpoint or distributed support is implemented.
- `rotation_check.py`: same CANN NS and shared synthetic gradients, FP32,
  original power/linear HiF8 and rotated FP32/HiF8 controls. The 500-step
  rotated-linear HiF8 error was worse than the original power codec; finite
  values alone do not qualify it. Reports contain matrix/parameter errors,
  not training loss. Optional timings include both rotations and all codec work;
  this Python reference is not a fused-performance comparison.
- `profile_pipeline.py`: a local actual-Muon timeline with TorchNPU's profiler,
  including complete state writes, independent bucket streams and actual CANN
  NS. It has no HCCL/backward and cannot qualify communication overlap.
- `gram_reference.py` / `gram_check.py`: move normalization past the first
  Gram using `sum(U_j @ U_j.T) / d^2`, then retain the supplied CANN NS loop.
  Real arithmetic is equivalent; BF16 rounding is not. One clean 12-case NPU
  screen found 0.2235%-0.2981% NS-output relative L2 drift; normalized X was
  unchanged. The validator also runs 500 synthetic shared-HiF8-momentum steps
  with FP32 master parameters. FP32 copies/partials are a numerical reference,
  not a fused speed/memory result or a changed production codec.
- `producer_1ulp.py`, `build_div_probe.py`, `validate_div_probe.py`: isolated
  0ULP/1ULP division research controls. FTZ stays disabled. The candidate reduced
  large raw producer time but failed the 500-step numerical screen; the old
  0ULP producer also differed from the native codec on this trajectory. Neither
  the new selector nor a relaxed tolerance is enabled in production.
- `profile_momentum.py`: optional actual producer PipeUtilization capture.
  No clean PMU run is available yet; task overlap alone does not identify the
  saturated pipeline.
- `moe_pipeline_check.py`: actual local Muon controls for the user's 48-expert
  shapes `(48,512,2560)` and `(48,2560,1024)`. Compare full-batch FP32/HiF8 with
  expert microbatch serial/overlap schedules using the unchanged CANN NS.
  A shared FP32 synthetic gradient is clipped over the complete expert group
  before each variant runs; NS still normalizes each expert independently.
  This does not replace the real model-wide clipping or implement HCCL routing.
  Same-batch serial/overlap values must match exactly, as must full/split
  momentum state. Full/split parameter drift is recorded separately.

From the repository root, after activating the target Python/CANN environment:

```bash
PYTHONPATH="$(pwd):${PYTHONPATH:-}" python \
  hif8_muon_dropin/experimental/build_probe.py --target a5pr --output /path/to/new_build

python -m hif8_muon_dropin.experimental.validate_probe --physical-card 1 \
  --build /path/to/new_build --output /path/to/new_lookup_run --steps 500 --benchmark

python -m hif8_muon_dropin.experimental.rotation_check --physical-card 7 \
  --output /path/to/new_rotation_run --steps 500

python -m hif8_muon_dropin.experimental.profile_pipeline --physical-card 7 \
  --output /path/to/new_trace --backend fused_hif8

# Optional paired local trace: same physical card, separate new directories.
# --prefetch ns_ready waits for current NS normalization/layout before prefetch.
python -m hif8_muon_dropin.experimental.profile_pipeline --physical-card 7 \
  --output /path/to/new_ns_ready_trace --backend fused_hif8 --prefetch ns_ready

# Numerical/synthetic-state feasibility only: no fused performance claim.
python -m hif8_muon_dropin.experimental.gram_check --physical-card 4 \
  --output /path/to/new_gram_check --state-steps 500 --chunk-columns 128

# Separate acceptance windows: small synthetic 500-step control, then one
# real-size timing case at a time. All reference/candidate arms stay on one card.
python -m hif8_muon_dropin.experimental.moe_pipeline_check --physical-card 1 \
  --only-small --output /path/to/new_moe_state_check

python -m hif8_muon_dropin.experimental.moe_pipeline_check --physical-card 1 \
  --skip-small --shapes 48,512,2560 --microbatches 8 --benchmark \
  --output /path/to/new_moe_timing_case
```

Use `--target a5` on the actual A5 SDK, then validate on that device. Do not copy
compiled libraries between environments. Include table loads, both rotations,
dtype/layout conversions and temporary memory in any end-to-end comparison.

The derivation and experiment matrix are in `docs/CUBE_COMPANDING_OPTIONS.md`.
