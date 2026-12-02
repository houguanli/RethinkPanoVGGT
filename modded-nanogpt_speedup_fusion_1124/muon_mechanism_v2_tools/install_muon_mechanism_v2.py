#!/usr/bin/env python3
"""Install/upgrade old v1 Muon probe safely without touching baseline math."""
from pathlib import Path
import ast
import shutil
import sys

ROOT = Path('records/track_3_optimization')
TARGET = ROOT / 'muon_mechanism_diag.py'
MUON = ROOT / 'muon_npu.py'
TRAIN = ROOT / 'train_gpt_npu.py'
SOURCE = Path(__file__).resolve().parent / 'muon_mechanism_diag.py'


def main():
    if not all(x.is_file() for x in (MUON, TRAIN, SOURCE)):
        raise SystemExit('Run from modded-nanogpt root (records/track_3_optimization required).')
    muon_src = MUON.read_text(encoding='utf-8')
    trainer_src = TRAIN.read_text(encoding='utf-8')
    if 'MUON_MECH_DIAG_EVERY' not in muon_src:
        print('[INSTALL] No v1 probe found. Installing baseline probe first.')
        if TARGET.exists():
            raise SystemExit(f'{TARGET} exists without the v1 hook. Inspect manually.')
        shutil.copy2(SOURCE, TARGET)
        # v1 installer expects exact original MuonNPU/trainer code anchors.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from apply_muon_mechanism_probe import main as install_v1
        install_v1()
        muon_src = MUON.read_text(encoding='utf-8')
        trainer_src = TRAIN.read_text(encoding='utf-8')
    else:
        if 'MUON_MECH_STOP_AT' not in trainer_src or 'measure_same_gradient(' not in muon_src:
            raise SystemExit('Partially installed v1 probe. Refusing an unsafe upgrade.')
        print('[INSTALL] Existing probe located; retaining current optimizer/trainer hooks.')
    # Optional final validation, needed because early break happens before the
    # normal loop's evaluate(step=1000) on the following iteration.
    guard = '        if stop_at > 0 and step + 1 >= stop_at:\n            if rank == 0:\n                print(f"[MUON_MECH] diagnostic stop at completed step={step+1}", flush=True)\n            break'
    guard_new = '''        if stop_at > 0 and step + 1 >= stop_at:
            # V2 final validation at diagnostic stop (does not affect model updates).
            if os.environ.get('MUON_MECH_FINAL_VAL', '1') == '1':
                sync_device(device)
                v = evaluate(model, val_loader, a, device, ws)
                mbytes = global_muon_state_bytes(muon, device, ws)
                if rank == 0:
                    print(f"[VAL] step={step+1} val_loss={v:.6f} diagnostic_final=1", flush=True)
                    _write_val_step(a, step+1, v)
                    with (out / "metrics.csv").open("a", newline="") as f:
                        csv.writer(f).writerow([step+1, (step+1)*a.global_batch_tokens, "", v, "", mbytes, local_peak_allocated(device), "", ""])
            if rank == 0:
                print(f"[MUON_MECH] diagnostic stop at completed step={step+1}", flush=True)
            break'''
    if '# V2 final validation at diagnostic stop' not in trainer_src:
        if guard not in trainer_src:
            raise SystemExit('Cannot locate v1 early-stop block; source not edited. Manually inspect trainer.')
        trainer_v2 = trainer_src.replace(guard, guard_new, 1)
        ast.parse(trainer_v2)
        backup = TRAIN.with_name(TRAIN.name + '.before_mechanism_v2')
        if not backup.exists():
            shutil.copy2(TRAIN, backup)
            print('[BACKUP]', backup)
        TRAIN.write_text(trainer_v2, encoding='utf-8')
        print('[UPGRADE] Added one final Validation pass at Step MUON_MECH_STOP_AT.')
    if TARGET.exists() and TARGET.read_bytes() != SOURCE.read_bytes():
        backup = TARGET.with_name(TARGET.name + '.before_mechanism_v2')
        if not backup.exists():
            shutil.copy2(TARGET, backup)
            print('[BACKUP]', backup)
    shutil.copy2(SOURCE, TARGET)
    for path in (MUON, TRAIN, TARGET):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        print('[SYNTAX OK]', path)
    print('[READY] V2 telemetry installed. MUON_MECH_DIAG_EVERY=0 disables it.')


if __name__ == '__main__':
    main()
