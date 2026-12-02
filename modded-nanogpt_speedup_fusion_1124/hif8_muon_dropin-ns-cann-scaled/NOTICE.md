# Source notices

This repository is a private integration package, not a new license grant.

- `upstream/moun_companding_complete.py` is the optimizer supplied by the user.
  Its Huawei copyright notice is preserved in the generated replacement.
- `upstream/pangu_scaled_ns.py` preserves the additional NS loop supplied by the
  user on 2026-11-04. The generated package includes the same independent reference.
  The `cann_ops_nn` adapter follows the supplied scale-add interface contract;
  the external vendor package and its binaries are not redistributed.
- `hif8_muon_dropin/_vendor/easyasc/` is a source snapshot of the user-authorized
  `ddddwee1/easyascv2` repository. `SOURCE_PROVENANCE.json` records the commit and
  the generated release manifest records every copied file. Existing source
  notices are retained. Vendoring does not change the rights in that source.
- The momentum kernels originate from the user's
  `moun_companding/easyasc_kernels` workspace. Version 0.2.0 changes the selected
  architecture facade and the HiF8 mask, zero and division paths. Original and
  current hashes are retained in the provenance and source manifest.
- The nanoGPT model and CUDA reference are derived from Keller Jordan's
  modded-nanogpt. Their upstream MIT notice is retained in
  [nano_gpt/LICENSE](nano_gpt/LICENSE).
- PyTorch, torch_npu and CANN are external prerequisites. Their binaries, keys,
  network configuration and private HCCL diagnostic libraries are not included.
