#!/usr/bin/env python3
"""Non-destructive patch: add optional mechanism diagnostics to existing nanoGPT.

Run from project root after copying muon_mechanism_diag.py to
records/track_3_optimization. Never changes normal behavior when
MUON_MECH_DIAG_EVERY=0. Requires the project's MuonNPU.step() architecture.
"""
from pathlib import Path
import ast
import shutil
import sys

ROOT = Path('records/track_3_optimization')
OPT = ROOT / 'muon_npu.py'
TRAIN = ROOT / 'train_gpt_npu.py'
DIAG = ROOT / 'muon_mechanism_diag.py'
FLAG = 'MUON_MECH_DIAG_EVERY'


def replace_one(s, old, new, name):
    count = s.count(old)
    if count != 1:
        raise RuntimeError(f'{name}: expected exactly 1 match; got {count}. No changes applied.')
    return s.replace(old, new, 1)


def main():
    if not all(p.is_file() for p in (OPT, TRAIN, DIAG)):
        raise SystemExit(f'Missing files. Copy muon_mechanism_diag.py to {DIAG}')

    opt_src, train_src = OPT.read_text(encoding='utf-8'), TRAIN.read_text(encoding='utf-8')
    if FLAG in opt_src:
        raise SystemExit('Probe already present; will not patch twice.')

    opt_new = replace_one(opt_src,
        'import math\n', 'import math\nimport os\n', 'muon_npu import math')
    opt_new = replace_one(opt_new,
        '        self.last_quant_rel_l2 = None\n\n    def _encode(self, m):',
        '''        self.last_quant_rel_l2 = None
        # Optional controlled study. Disabled by default and never affects training
        # math when disabled. Run only on an FP32 checkpoint reference branch.
        self.mechanism_diag_every = int(os.environ.get("MUON_MECH_DIAG_EVERY", "0"))
        self.mechanism_diag_max_mats = int(os.environ.get("MUON_MECH_MAX_MATS", "4"))
        self.mechanism_diag_gamma = float(os.environ.get("MUON_MECH_GAMMA", "3.0"))
        self.diag_names = {}

    def _encode(self, m):''', 'MuonNPU.__init__')
    opt_new = replace_one(opt_new,
        '                    st = self.state[p]\n                    if "momentum_q" in st:',
        '''                    st = self.state[p]
                    if (self.mechanism_diag_every > 0 and self.state_mode == "fp32"
                            and "momentum_q" in st):
                        raise RuntimeError("Mechanism probe requires an FP32 momentum checkpoint, not HiF8")
                    if "momentum_q" in st:''', 'FP32 checkpoint guard')
    opt_new = replace_one(opt_new,
        '        self.last_quant_rel_l2 = None\n        for group in self.param_groups:',
        '''        self.last_quant_rel_l2 = None
        mechanism_count = 0
        for group in self.param_groups:''', 'MuonNPU.step preloop')
    opt_new = replace_one(opt_new,
        '''                    # Original Track 3 EMA momentum and Nesterov expression.
                    m.lerp_(g.float(), 1 - group["mu"])''',
        '''                    # OPTIONAL DIAGNOSTICS: BEFORE changing the FP32 momentum.
                    # Both codec branches see the identical m and g on this step.
                    if (self.state_mode == "fp32" and rank == 0
                            and self.mechanism_diag_every > 0
                            and step_index % self.mechanism_diag_every == 0
                            and (self.mechanism_diag_max_mats <= 0
                                 or mechanism_count < self.mechanism_diag_max_mats)):
                        from muon_mechanism_diag import measure_same_gradient
                        measure_same_gradient(
                            step=step_index,
                            tensor_name=self.diag_names.get(id(p), f"matrix_{i}"),
                            previous_fp32_momentum=m,
                            gradient=g,
                            momentum_coeff=group["mu"],
                            ns_function=newton_schulz,
                            encode_function=quantize_hif8_momentum,
                            decode_function=dequantize_hif8_momentum,
                            group_size=self.group_size,
                            gamma=self.mechanism_diag_gamma,
                        )
                        mechanism_count += 1
                    # Original Track 3 EMA momentum and Nesterov expression.
                    m.lerp_(g.float(), 1 - group["mu"])''', 'MuonNPU.step before momentum update')

    train_new = replace_one(train_src,
        '    adam, muon = create_optimizers(model, a)\n',
        '''    adam, muon = create_optimizers(model, a)
    # Layer names are diagnostic metadata, not model or optimizer state.
    muon.diag_names = {id(p): name for name, p in model.named_parameters()}
''', 'trainer optimizer setup')
    train_new = replace_one(train_new,
        '    barrier()\n    if rank == 0:\n        print(f"[DONE] elapsed_s=',
        '''        # Early stop WITHOUT changing a.train_steps: LR schedule and
        # checkpoint train_steps compatibility remain unchanged.
        stop_at = int(os.environ.get("MUON_MECH_STOP_AT", "0"))
        if stop_at > 0 and step + 1 >= stop_at:
            if rank == 0:
                print(f"[MUON_MECH] diagnostic stop at completed step={step+1}", flush=True)
            break
    barrier()
    if rank == 0:
        print(f"[DONE] elapsed_s=''', 'trainer early-stop hook')

    ast.parse(opt_new)
    ast.parse(train_new)
    # Atomic-ish preservation: both source files must match before any edits.
    for p in (OPT, TRAIN):
        backup = p.with_name(p.name + '.before_mechanism_probe')
        if backup.exists():
            raise SystemExit(f'Backup exists: {backup}; refusing to overwrite.')
    for p, new in [(OPT, opt_new), (TRAIN, train_new)]:
        backup = p.with_name(p.name + '.before_mechanism_probe')
        shutil.copy2(p, backup)
        p.write_text(new, encoding='utf-8')
        print(f'Patched {p}; backup {backup}')
    print('Ready. Default behavior unchanged; set MUON_MECH_DIAG_EVERY>0 to enable.')


if __name__ == '__main__':
    main()
