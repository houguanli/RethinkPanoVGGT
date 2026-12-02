"""Atomic single-file deployment with hash-checked backup and restore."""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat

PACKAGE = Path(__file__).resolve().parent


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path, data, mode=None):
    temporary = path.with_name(path.name + ".hif8_tmp")
    if temporary.exists():
        raise FileExistsError("leftover deployment temporary file: " + str(temporary))
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            temporary.chmod(mode)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def deploy(optimizer_file, allow_source_drift=False):
    target = Path(optimizer_file).expanduser().resolve()
    original = target.read_bytes()
    replacement = (PACKAGE / "replacement/moun_companding_complete.py").read_bytes()
    if original == replacement:
        return {"status": "already_installed", "target": str(target), "sha256": _digest(replacement)}
    expected = json.loads((PACKAGE / "SOURCE_PROVENANCE.json").read_text())["user_optimizer_sha256"]
    record_path = target.with_name(target.name + ".hif8_dropin.json")
    previous = json.loads(record_path.read_text()) if record_path.exists() else None
    managed_upgrade = previous is not None and _digest(original) in (
        {previous["replacement_sha256"]} | set(previous.get("accepted_replacements", [])))
    recovery_original = original
    previous_backup = None
    if managed_upgrade:
        previous_backup = Path(previous["backup"])
        recovery_original = previous_backup.read_bytes()
        if _digest(recovery_original) != previous["original_sha256"]:
            raise ValueError("managed deployment backup was edited; refusing an unchecked upgrade")
    if _digest(original) != expected and not allow_source_drift and not managed_upgrade:
        raise ValueError("target differs from the supplied optimizer (sha256={}). Review docs/optimizer_changes.patch, "
                         "then use --allow-source-drift only for an intentional compatible replacement".format(_digest(original)))
    names = {node.name for node in ast.parse(original.decode()).body if isinstance(node, ast.ClassDef)}
    if not names.intersection({"Muon", "FsdpMuon"}):
        raise ValueError("target is not a Muon/FsdpMuon optimizer file")
    mode = stat.S_IMODE(target.stat().st_mode)
    backup = previous_backup or target.with_name(target.name + ".pre_hif8_dropin." + _digest(recovery_original)[:16] + ".bak")
    if backup.exists():
        if backup.read_bytes() != recovery_original:
            raise ValueError("backup hash collision or edited backup: " + str(backup))
    else:
        with backup.open("xb") as stream:
            stream.write(recovery_original)
        backup.chmod(mode)
    record = {"status": "installed", "target": str(target), "backup": str(backup),
              "original_sha256": _digest(recovery_original), "replacement_sha256": _digest(replacement),
              "original_mode": previous["original_mode"] if managed_upgrade else mode,
              "source_drift_explicitly_allowed": allow_source_drift or bool(managed_upgrade and previous.get("source_drift_explicitly_allowed")),
              "accepted_replacements": sorted(({_digest(original)} | set(previous.get("accepted_replacements", []))) if managed_upgrade else set()),
              "installed_utc": datetime.now(timezone.utc).isoformat()}
    # Write recovery information first; an interruption can always identify the
    # exact backup. The optimizer file itself is replaced in one atomic rename.
    _atomic_write(record_path, (json.dumps(record, indent=2) + "\n").encode())
    _atomic_write(target, replacement, mode)
    return record


def restore(optimizer_file):
    target = Path(optimizer_file).expanduser().resolve()
    record_path = target.with_name(target.name + ".hif8_dropin.json")
    record = json.loads(record_path.read_text())
    backup = Path(record["backup"])
    original = backup.read_bytes()
    if _digest(original) != record["original_sha256"]:
        raise ValueError("backup was modified; refusing an unchecked restore")
    current = _digest(target.read_bytes())
    if current == record["original_sha256"]:
        return {"status": "already_restored", "target": str(target)}
    if current not in {record["replacement_sha256"]} | set(record.get("accepted_replacements", [])):
        raise ValueError("optimizer was edited after installation; preserve the edits before restoring")
    _atomic_write(target, original, record["original_mode"])
    record["status"] = "restored"
    record["restored_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_write(record_path, (json.dumps(record, indent=2) + "\n").encode())
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer-file", required=True)
    parser.add_argument("--allow-source-drift", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    result = restore(args.optimizer_file) if args.restore else deploy(args.optimizer_file, args.allow_source_drift)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
