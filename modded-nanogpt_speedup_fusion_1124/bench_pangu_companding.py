#!/usr/bin/env python3
"""Native HiF8-G128 vs MXFP8-B32; independent Q/DQ timing; print only."""
import argparse
import json
import math
import random
import statistics
import time
import torch
import torch_npu


def f_pow(x):
    return x.sign() * x.abs().pow(3.0)


def f_cube(x):
    return x * x * x


def inverse_math_fp32(z):
    return z.sign() * z.abs().pow(1.0 / 3.0)


def i_pow(y):
    return inverse_math_fp32(y.float())


def lut_indices(y):
    return y.contiguous().view(torch.int16).to(torch.int64).bitwise_and(65535)


def lut_lookup(idx, table):
    return torch.index_select(table, 0, idx.flatten()).reshape(idx.shape)


def i_lut(y, table):
    return lut_lookup(lut_indices(y), table)


def make_lut(device):
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    return i_pow(bits.view(torch.bfloat16)).to(device)


def metrics(ref, got):
    ref, got = ref.flatten(), got.flatten()
    ss = ee = maximum = 0.0
    for i in range(0, ref.numel(), 262144):
        x, y = ref[i:i+262144].float(), got[i:i+262144].float()
        if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
            raise RuntimeError('Nonfinite values in accuracy check')
        d = y - x
        ss += x.square().sum().item()
        ee += d.square().sum().item()
        maximum = max(maximum, d.abs().max().item())
    return math.sqrt(ee / max(ss, 1e-300)), maximum


def benchmark(funcs, a):
    samples = {k: ([], []) for k in funcs}
    for fn in funcs.values():
        for _ in range(a.warmup):
            out = fn()
        torch.npu.synchronize()
        del out
    rng = random.Random(1234)
    for _ in range(a.repeats):
        order = list(funcs)
        rng.shuffle(order)
        for name in order:
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            begin.record()
            for _ in range(a.iters):
                out = funcs[name]()
            end.record()
            torch.npu.synchronize()
            wall = (time.perf_counter()-t0)*1e6/a.iters
            event = begin.elapsed_time(end)*1000/a.iters
            samples[name][0].append(event)
            samples[name][1].append(wall)
            del out
    return {k: (statistics.median(v[0]), statistics.median(v[1]))
            for k, v in samples.items()}


def mx_quant(z, alg):
    return torch_npu.npu_dynamic_mx_quant(
        z, axis=-1, round_mode='rint', dst_type=torch.float8_e4m3fn,
        block_size=32, scale_alg=alg)


@torch.no_grad()
def mx_selfcheck(a):
    # Only this SMALL selfcheck uses CPU decoding. Timing is native NPU Q/DQ.
    z = torch.linspace(-1, 1, 1024).reshape(4, 256)
    z *= torch.tensor([0.001, 0.1, 1.0, 10.0]).reshape(4, 1)
    z[0, :32] = 0
    q, s = mx_quant(z.to(a.device).to(torch.bfloat16), a.mx_scale_alg)
    y = torch_npu.npu_anti_mx_quant(q, s, axis=-1, dst_type=15, src_type=292)
    torch.npu.synchronize()
    if q.dtype != torch.float8_e4m3fn or y.dtype != torch.bfloat16:
        raise RuntimeError('Unexpected native MX Q/DQ dtype')
    sb = s.cpu().contiguous().view(torch.uint8).reshape(4, -1)[:, :8]
    if sb.shape != (4, 8) or bool((sb == 255).any()):
        raise RuntimeError('Unexpected MX scale layout or NaN scale')
    scales = torch.tensor([math.ldexp(1.0, i-127) for i in range(255)])
    ref = q.cpu().float().reshape(4, 8, 32)*scales[sb.long()].unsqueeze(-1)
    ref = ref.reshape(4, 256).to(torch.bfloat16)
    rel, _ = metrics(ref, y.cpu())
    if rel > 1e-6:
        raise RuntimeError(f'Native MX DQ selfcheck failed: relL2={rel}')
    print(f'MX NATIVE SELFTEST PASS relL2={rel:.3e}', flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='npu:0')
    p.add_argument('--formats', default='hif8,mxfp8')
    p.add_argument('--group', type=int, choices=[128], default=128)
    p.add_argument('--hif8-max', type=float, default=15.0)
    p.add_argument('--mx-scale-alg', type=int, choices=[0, 1], default=1)
    p.add_argument('--mx-row', type=int, default=256)
    p.add_argument('--std', type=float, default=0.02)
    p.add_argument('--shapes', default='128x128,512x512,1024x1024,4096x4096,48x512x2560,48x2560x1024')
    p.add_argument('--max-numel', type=int, default=125829120)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iters', type=int, default=30)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--diag-repeats', type=int, default=5)
    p.add_argument('--quant-alert', type=float, default=0.05)
    p.add_argument('--backend', choices=['none'], default='none')
    a = p.parse_args()
    if min(a.max_numel, a.warmup, a.iters, a.repeats, a.diag_repeats) <= 0:
        p.error('counts must be positive')
    if any(not math.isfinite(v) or v <= 0 for v in
           (a.std, a.hif8_max, a.quant_alert)):
        p.error('std/hif8-max/quant-alert must be finite and positive')
    formats = list(dict.fromkeys(a.formats.split(',')))
    if not formats or not set(formats) <= {'hif8', 'mxfp8'}:
        p.error('--formats must contain hif8 and/or mxfp8')
    if a.mx_row <= 0 or a.mx_row % 64:
        p.error('--mx-row must be a positive multiple of 64')
    if not torch.npu.is_available():
        raise RuntimeError('Ascend NPU required')
    torch.npu.set_device(a.device)
    if 'mxfp8' in formats:
        for name in ('npu_dynamic_mx_quant', 'npu_anti_mx_quant'):
            if not callable(getattr(torch_npu, name, None)):
                raise RuntimeError(f'{name} missing; native MX Q/DQ required')
        mx_selfcheck(a)
    print(json.dumps(dict(args=vars(a), torch=torch.__version__,
        torch_npu=getattr(torch_npu, '__version__', 'unknown'),
        device=torch.npu.get_device_name()), indent=2), flush=True)
    print('Eager only; no profiler; no result files. Times=us/call.')
    print('Q input, DQ input, flatten/group/padding and LUT built outside timed regions.')
    print('Native Q/DQ unchanged. Independent components and full regions printed separately.')
    print('Rows are independently timed; overlapping stages must not be summed.')
    table = make_lut(a.device)
    summary = []
    for si, spec in enumerate(a.shapes.split(',')):
        shape = tuple(int(v) for v in spec.split('x'))
        if not shape or min(shape) <= 0:
            raise ValueError('Invalid shape: '+spec)
        n = math.prod(shape)
        if n > a.max_numel:
            print('SKIP', spec, 'exceeds --max-numel', flush=True)
            continue
        for codec in formats:
            tag = 'HiF8_G128' if codec == 'hif8' else f'MXFP8_B32_A{a.mx_scale_alg}'
            torch.manual_seed(1234+si)
            x = torch.randn(shape, device=a.device, dtype=torch.float32)*a.std
            x.flatten()[::4096] = 0
            row_width = 128 if codec == 'hif8' else a.mx_row
            flat = x.flatten()
            pad = (-n) % row_width
            if pad:
                flat = torch.cat((flat, flat.new_zeros(pad)))
            g = flat.reshape(-1, row_width)

            def q_native(z):
                if codec == 'mxfp8':
                    return mx_quant(z, a.mx_scale_alg)
                return torch_npu.npu_dynamic_quant(z,
                    dst_type=torch_npu.hifloat8, quant_mode='pertoken',
                    dst_type_max=a.hif8_max)

            def normalize_state(qq, ss):
                if codec == 'hif8':
                    return qq.contiguous(), ss.float().contiguous()
                return qq, ss  # Preserve native packed E8M0 layout.

            def q_state(z):
                return normalize_state(*q_native(z))

            def dq(qq, ss):
                if codec == 'mxfp8':
                    return torch_npu.npu_anti_mx_quant(
                        qq, ss, axis=-1, dst_type=15, src_type=292)
                return torch_npu.npu_anti_quant(qq, ss, dst_dtype=torch.bfloat16)

            def encode(fwd):
                return q_state(fwd(g).to(torch.bfloat16))

            def restore(inv, qq, ss):
                return inv(dq(qq, ss)).flatten()[:n].reshape(shape)

            def rt(fwd, inv):
                qq, ss = encode(fwd)
                return restore(inv, qq, ss)

            inv_lut = lambda z: i_lut(z, table)
            print(f'\nSHAPE={spec} CODEC={tag}', flush=True)
            for j in range(a.diag_repeats):
                got = rt(f_pow, i_pow)
                rel, maximum = metrics(x, got)
                print(f' CHECK quant_repeat_{j} relL2={rel:.6e} maxAbs={maximum:.6e}', flush=True)
                if rel > a.quant_alert:
                    print(' ALERT quantization error exceeds threshold', flush=True)
                del got
            companded = f_pow(g)                 # Prebuilt FP32 cast input.
            quant_input = companded.to(torch.bfloat16)  # Prebuilt Q input.
            q, s = q_state(quant_input)           # Prebuilt DQ input.
            y = dq(q, s)                         # Prebuilt inverse input.
            if y.dtype != torch.bfloat16:
                raise RuntimeError('BF16 dequant output required by LUT')
            for label, ref_fn, got_fn in [
                ('cube_vs_pow', lambda: companded, lambda: f_cube(g)),
                ('lut_vs_pow', lambda: i_pow(y), lambda: inv_lut(y)),
                ('roundtrip_new_vs_old', lambda: rt(f_pow, i_pow),
                 lambda: rt(f_cube, inv_lut))]:
                ref, got = ref_fn(), got_fn()
                rel, maximum = metrics(ref, got)
                print(f' CHECK {label} relL2={rel:.6e} maxAbs={maximum:.6e}', flush=True)
                del ref, got
            stored = q.numel()*q.element_size()+s.numel()*s.element_size()
            print(f' STATE q={tuple(q.shape)} {q.dtype}; scale={tuple(s.shape)} '
                  f'{s.dtype}; group/block={128 if codec=="hif8" else 32}; '
                  f'physical_row={row_width}; pad={pad}; '
                  f'storage_MiB={stored/2**20:.3f}; bits/elem={stored*8/n:.3f}', flush=True)
            # Each path gets its OWN real stage inputs, all prepared outside timing.
            # No other stage is executed inside a component measurement.
            fast_companded = f_cube(g)
            fast_quant_input = fast_companded.to(torch.bfloat16)
            qr0, sr0 = q_native(quant_input)
            qr1, sr1 = q_native(fast_quant_input)
            q0, s0 = normalize_state(qr0, sr0)
            q1, s1 = normalize_state(qr1, sr1)
            y0, y1 = dq(q0, s0), dq(q1, s1)
            inverse_input0 = y0.float()
            inverse_input1 = lut_indices(y1)
            inverse_output0 = inverse_math_fp32(inverse_input0)
            inverse_output1 = lut_lookup(inverse_input1, table)

            components = {
                '01_compand_forward/pow': lambda: f_pow(g),
                '01_compand_forward/fast': lambda: f_cube(g),
                '02_cast_BF16/pow': lambda: companded.to(torch.bfloat16),
                '02_cast_BF16/fast': lambda: fast_companded.to(torch.bfloat16),
                '03_quant_native/pow': lambda: q_native(quant_input),
                '03_quant_native/fast': lambda: q_native(fast_quant_input),
                '04_state_layout/pow': lambda: normalize_state(qr0, sr0),
                '04_state_layout/fast': lambda: normalize_state(qr1, sr1),
                '05_dequant_native/pow': lambda: dq(q0, s0),
                '05_dequant_native/fast': lambda: dq(q1, s1),
                '06_inverse_prepare/pow': lambda: y0.float(),
                '06_inverse_prepare/fast': lambda: lut_indices(y1),
                '07_inverse_compute/pow': lambda: inverse_math_fp32(inverse_input0),
                '07_inverse_compute/fast': lambda: lut_lookup(inverse_input1, table),
                '08_restore_view/pow': lambda: inverse_output0.flatten()[:n].reshape(shape),
                '08_restore_view/fast': lambda: inverse_output1.flatten()[:n].reshape(shape),
            }
            whole = {
                'inverse_total/pow': lambda: i_pow(y0),
                'inverse_total/fast': lambda: inv_lut(y1),
                'encode_total/pow': lambda: encode(f_pow),
                'encode_total/fast': lambda: encode(f_cube),
                'decode_total/pow': lambda: restore(i_pow, q0, s0),
                'decode_total/fast': lambda: restore(inv_lut, q1, s1),
                'roundtrip/pow': lambda: rt(f_pow, i_pow),
                'roundtrip/fast': lambda: rt(f_cube, inv_lut),
            }
            print(' TABLE A: COMPONENTS ONLY -- no Q/DQ included in companding rows.', flush=True)
            print(' 06: pow=BF16->FP32; fast=BF16 bit-pattern->integer indices.', flush=True)
            print(' 07: pow=sign/abs/root on FP32; fast=gather FP32 values from LUT.', flush=True)
            print(' 04/08 may be metadata-only; their wall time includes Python overhead.', flush=True)
            leaf_times = benchmark(components, a)
            total_times = benchmark(whole, a)

            def print_table(times):
                print(f' {"step / path":32s} {"event_us":>12s} {"wall_us":>12s} '
                      f'{"event_x":>9s} {"wall_x":>9s}', flush=True)
                for name, (ev, wall) in times.items():
                    base_name = name.rsplit('/', 1)[0]+'/pow'
                    be, bw = times[base_name]
                    ex = f'{be/ev:.3f}' if ev > 0 else 'n/a'
                    wx = f'{bw/wall:.3f}' if wall > 0 else 'n/a'
                    print(f' {name:32s} {ev:12.3f} {wall:12.3f} '
                          f'{ex:>9s} {wx:>9s}', flush=True)
            print_table(leaf_times)
            print(' TABLE B: COMPLETE REGIONS -- each row measured by running that region.', flush=True)
            print(' inverse_total=06+07; encode_total=01..04; '
                  'decode_total=05..08; roundtrip=01..08.', flush=True)
            print(' These are region definitions, NOT sums of independently measured timings.', flush=True)
            print_table(total_times)
            rel, maximum = metrics(x, rt(f_cube, inv_lut))
            summary.append(dict(shape=spec, codec=tag, leaf=leaf_times,
                                total=total_times, rel=rel))
            del components, whole
            del x, flat, g, companded, quant_input, q, s, y
            del fast_companded, fast_quant_input, qr0, sr0, qr1, sr1
            del q0, s0, q1, s1, y0, y1
            del inverse_input0, inverse_input1, inverse_output0, inverse_output1
            torch.npu.synchronize()
    print('\nCROSS-CODEC COMPONENT COMPARISON (wall_us):', flush=True)
    for row in summary:
        print(f" SHAPE={row['shape']} CODEC={row['codec']}", flush=True)
        for label in ['01_compand_forward','02_cast_BF16','03_quant_native',
                      '04_state_layout','05_dequant_native','06_inverse_prepare',
                      '07_inverse_compute','08_restore_view']:
            t = row['leaf']
            print(f"  {label:24s} pow={t[label+'/pow'][1]:11.3f} "
                  f"fast={t[label+'/fast'][1]:11.3f}", flush=True)
        t = row['total']
        old, new = t['roundtrip/pow'][1], t['roundtrip/fast'][1]
        print(f"  RT: pow={old:.3f} fast={new:.3f} us; speedup={old/new:.3f}x; "
              f"quant_relL2={row['rel']:.6e}", flush=True)
    print('\nDone. Results printed only.', flush=True)


if __name__ == '__main__':
    main()
