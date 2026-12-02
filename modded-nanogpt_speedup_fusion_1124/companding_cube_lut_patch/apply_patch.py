#!/usr/bin/env python3
"""Install into the mechanism-v2 nanoGPT project without replacing trainer/optimizer."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import errno
import tempfile

MARKER = '# MUON_CUBE_LUT_PATCH_V1'
MARKER_V2 = '# MUON_CODE256_PATCH_V2'
SOURCE = Path(__file__).resolve().parent / 'companding_accel.py'
WRITE_MODE = 'auto'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Unrecognized codec: expected one occurrence of {old!r}; no edits made')
    return source.replace(old, new, 1)


def function_span(src, name):
    nodes = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise RuntimeError(f'Expected one {name}; no edits made')
    node = nodes[0]
    lines = src.splitlines(keepends=True)
    return sum(map(len, lines[:node.lineno-1])), sum(map(len, lines[:node.end_lineno]))


def transform_v1(src):
    if MARKER in src:
        return src
    lo, hi = function_span(src, 'quantize_hif8_momentum')
    body = replace_once(src[lo:hi], 'flat = _signed_power(flat, gamma)',
                        'flat = _cube_lut_forward(flat, gamma)')
    src = src[:lo]+body+src[hi:]
    lo, hi = function_span(src, 'dequantize_hif8_momentum')
    body = src[lo:hi]
    if 'torch_npu.npu_anti_quant(' not in body or 'dst_dtype=torch.bfloat16' not in body:
        raise RuntimeError('Expected native BF16 npu_anti_quant codec; no edits made')
    body = replace_once(body, ').float()', ')')
    body = replace_once(body,
        '    if companding:\n        restored = _signed_power(restored, 1.0 / gamma)\n',
        '    if companding:\n        restored = _cube_lut_inverse(restored, gamma)\n'
        '    else:\n        restored = restored.float()\n')
    src = src[:lo]+body+src[hi:]
    src += ('\n'+MARKER+'\nfrom companding_accel import '
            'forward as _cube_lut_forward, inverse as _cube_lut_inverse\n')
    ast.parse(src)
    return src


def transform(src):
    if MARKER_V2 in src:
        return src
    src = transform_v1(src)
    lo, hi = function_span(src, 'dequantize_hif8_momentum')
    body = src[lo:hi]
    anchor = '    try:\n        restored = torch_npu.npu_anti_quant('
    dispatch = ('    if companding and _code256_mode(gamma) == "code256_int32":\n'
                '        return _code256_inverse(q_data, scale, shape, gamma)\n\n')
    body = replace_once(body, anchor, dispatch+anchor)
    src = src[:lo]+body+src[hi:]
    src += ('\n'+MARKER_V2+'\nfrom companding_accel import '
            'mode_for_inverse as _code256_mode, inverse_codes as _code256_inverse\n')
    ast.parse(src)
    return src


def digest(b):
    return hashlib.sha256(b).hexdigest()


def direct_write(path, data):
    # Compatible with mounts that permit normal writes but reject rename.
    with path.open('wb') as f:
        f.write(data)
        f.flush()
    if path.read_bytes() != data:
        raise RuntimeError(f'Written bytes failed verification: {path}')


def atomic_write(path, data):
    if WRITE_MODE == 'direct':
        direct_write(path, data)
        return
    fd, name = tempfile.mkstemp(prefix='.companding_patch_', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        try:
            os.replace(name, path)
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EACCES, errno.EXDEV,
                                 errno.ENOSYS, errno.EOPNOTSUPP):
                raise
            print(f'[WRITE FALLBACK] rename unavailable for {path.name}; using direct write')
            direct_write(path, data)
        if path.read_bytes() != data:
            raise RuntimeError(f'Written bytes failed verification: {path}')
    finally:
        if os.path.exists(name):
            try:
                os.unlink(name)
            except OSError as exc:
                print(f'[TEMP CLEANUP] Could not remove {name}: {exc}')


def install_files(changes):
    # Best-effort rollback, backed by an untouched original codec backup.
    before = {p: (p.read_bytes() if p.exists() else None) for p, _ in changes}
    attempted = []
    try:
        for path, data in changes:
            attempted.append(path)
            atomic_write(path, data)
    except Exception as exc:
        failures = []
        for path in reversed(attempted):
            try:
                if before[path] is None:
                    if path.exists():
                        path.unlink()
                else:
                    direct_write(path, before[path])
            except Exception as rollback_exc:
                failures.append(f'{path}: {rollback_exc}')
        if failures:
            raise RuntimeError('Installation failed; rollback incomplete. '
                'Original codec backup retained. '+str(exc)+'; '+ '; '.join(failures)) from exc
        raise RuntimeError('Installation failed; target files rolled back: '+str(exc)) from exc


def main():
    global WRITE_MODE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='.')
    ap.add_argument('--restore', action='store_true')
    ap.add_argument('--write-mode', choices=['auto', 'direct'], default='auto')
    args = ap.parse_args()
    WRITE_MODE = args.write_mode
    root = Path(args.root).resolve()
    folder = root/'records/track_3_optimization'
    codec = folder/'hif8_codec.py'
    helper = folder/'companding_accel.py'
    backup = codec.with_name(codec.name+'.before_cube_lut')
    manifest = folder/'companding_cube_lut_manifest.json'
    if args.restore:
        if not backup.is_file() or not manifest.is_file():
            raise SystemExit('No installed backup/manifest found')
        meta = json.loads(manifest.read_text())
        if digest(codec.read_bytes()) != meta['patched_sha256']:
            raise SystemExit('Codec changed after patch; refusing to overwrite later edits')
        if helper.exists() and digest(helper.read_bytes()) != meta['helper_sha256']:
            raise SystemExit('Helper changed after install; refusing restore')
        atomic_write(codec, backup.read_bytes())
        if helper.exists():
            helper.unlink()
        print('[RESTORED]', codec)
        return
    if not all((folder/f).is_file() for f in ('hif8_codec.py','muon_npu.py','train_gpt_npu.py')):
        raise SystemExit('Run from nanoGPT root, or pass --root /path/to/modded-nanogpt')
    src = codec.read_text()
    opt = (folder/'muon_npu.py').read_text()
    trainer = (folder/'train_gpt_npu.py').read_text()
    if 'MUON_MECH_DIAG_EVERY' not in opt or 'MUON_MECH_STOP_AT' not in trainer:
        raise SystemExit('Mechanism-v2 project hooks not found; no edits made. Install the named v2 package first.')
    if 'dt_ms' not in trainer or 'quantize_hif8_momentum' not in opt:
        raise SystemExit('Expected training timing/HiF8 codec integration not found; no edits made')
    new = transform(src).encode()
    helper_bytes = SOURCE.read_bytes()
    ast.parse(helper_bytes)
    if MARKER_V2 in src and helper.is_file() and helper.read_bytes() == helper_bytes:
        print('[ALREADY INSTALLED] Code256 upgrade already present')
        return
    upgrading = MARKER in src
    if upgrading:
        if not backup.is_file() or not manifest.is_file() or not helper.is_file():
            raise SystemExit('Existing managed patch is incomplete; no edits made')
        previous = json.loads(manifest.read_text())
        if digest(codec.read_bytes()) != previous['patched_sha256']:
            raise SystemExit('Codec changed since previous install; refusing overwrite')
        if digest(helper.read_bytes()) != previous['helper_sha256']:
            raise SystemExit('Helper changed since previous install; refusing overwrite')
        # Preserve immediate pre-upgrade state in addition to the original backup.
        for path in (codec, helper, manifest):
            checkpoint = path.with_name(path.name+'.before_code256')
            if not checkpoint.exists():
                with checkpoint.open('xb') as f:
                    f.write(path.read_bytes())
    else:
        if helper.exists() and helper.read_bytes() != helper_bytes:
            raise SystemExit('Different companding_accel.py exists; refusing overwrite')
        if backup.exists():
            if backup.read_bytes() != src.encode():
                raise SystemExit('Existing backup differs; refusing overwrite')
        else:
            with backup.open('xb') as f:
                f.write(src.encode())
            if backup.read_bytes() != src.encode():
                raise SystemExit('Backup verification failed; no target code modified')
    meta = dict(original_sha256=digest(backup.read_bytes()), patched_sha256=digest(new),
                helper_sha256=digest(helper_bytes), source='muon_mechanism_v2_step0_1000',
                optimizer_trainer_unchanged=True)
    install_files([(helper, helper_bytes),
                   (manifest, json.dumps(meta, indent=2).encode()),
                   (codec, new)])
    print('[PATCHED]', codec)
    print('[ADDED]', helper)
    print('[BACKUP]', backup)
    print('[READY] MUON_COMPANDING_IMPL=pow / cube_lut / code256_int32; training math/logging retained')


if __name__ == '__main__':
    main()
