#!/usr/bin/env python3
"""HiF8 inverse-companding validation: native BF16/FP32 vs unfused 256-code LUT.
Print only. No training, custom kernel, profiler, result files or software quantizer.
"""
import argparse
import math
import random
import statistics
import time
import torch
import torch_npu


def root(x):
    return x.sign() * x.abs().pow(1.0 / 3.0)


def error(ref, got):
    ref, got = ref.flatten(), got.flatten()
    ss = ee = mx = 0.0
    for i in range(0, ref.numel(), 262144):
        dtype = torch.float64 if ref.device.type == 'cpu' else torch.float32
        a = ref[i:i+262144].to(dtype)
        b = got[i:i+262144].to(dtype)
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            raise RuntimeError('Nonfinite value in validation')
        d = b - a
        ss += a.square().sum().item()
        ee += d.square().sum().item()
        mx = max(mx, d.abs().max().item())
    return math.sqrt(ee / max(ss, 1e-300)), mx


def dq(q, scale, dtype):
    return torch_npu.npu_anti_quant(q, scale, dst_dtype=dtype)


def quant(x, group, maximum):
    # x is already padded and grouped FP32; cube and BF16 cast included.
    z = (x * x * x).to(torch.bfloat16)
    q, s = torch_npu.npu_dynamic_quant(
        z, dst_type=torch_npu.hifloat8,
        quant_mode='pertoken', dst_type_max=maximum)
    if q.dtype != torch.uint8:
        raise RuntimeError(f'Expected raw HiF8 uint8, got {q.dtype}')
    return q.contiguous(), s.float().reshape(-1).contiguous()


def make_tables(device):
    # Decode all REAL HiF8 codes with UNIT scale; uint8 numeric values are NOT D(q).
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(2, 128)
    codes = codes.to(device)
    values = dq(codes, torch.ones(2, device=device), torch.bfloat16).cpu().float()
    decoded = values.flatten()
    finite = torch.isfinite(decoded)
    # Independent double-precision roots, then FP32 table. Invalid codes stay NaN.
    t256 = root(decoded.double()).float().to(device)
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    t65536 = root(bits.view(torch.bfloat16).float()).to(device)

    # Verify multiplicative-scale semantics and code layout on all codes at 8 scales.
    probe_q = codes.repeat(4, 1)
    probe_s = torch.tensor([1e-5, .125, .5, 1., 1.3, 2., 8., 13.], device=device)
    actual = dq(probe_q, probe_s, torch.bfloat16).cpu().float()
    expected = (decoded.double()[probe_q.cpu().long()]
                * probe_s.cpu().double().reshape(-1, 1)).to(torch.bfloat16).float()
    if not torch.equal(torch.isfinite(actual), torch.isfinite(expected)):
        raise RuntimeError('Codebook/scale finite pattern mismatch; do not use 256-LUT')
    mask = torch.isfinite(expected)
    if not torch.equal(actual[mask], expected[mask]):
        raise RuntimeError('Unit-scale codebook does not reproduce native BF16 DQ; stopping')
    print(f'CODEBOOK PASS: {int(finite.sum())}/256 finite codes; '
          'native BF16 DQ matched independent code*scale rounding at 8 scales.', flush=True)
    print('Tables initialized once: BF16 LUT=256 KiB; HiF8 root LUT=1 KiB.', flush=True)
    return decoded, t256, t65536


def inverse_bf16_pow(q, s):
    return root(dq(q, s, torch.bfloat16).float())


def bf16_indices(y):
    return y.contiguous().view(torch.int16).to(torch.int64).bitwise_and(65535)


def lookup(table, idx):
    return torch.index_select(table, 0, idx.flatten()).reshape(idx.shape)


def inverse_bf16_lut(q, s, table):
    return lookup(table, bf16_indices(dq(q, s, torch.bfloat16)))


def inverse_fp32_pow(q, s):
    return root(dq(q, s, torch.float32))


def inverse_code256(q, s, table, index_dtype):
    idx = q.to(index_dtype)  # Still a FULL-SIZE index tensor in this unfused version.
    out = lookup(table, idx)
    scale_root = s.pow(1.0 / 3.0).reshape(-1, 1)
    return out.mul_(scale_root)  # Reuse gathered FP32 output; no extra product tensor.


def benchmark(funcs, a):
    samples = {k: ([], []) for k in funcs}
    for fn in funcs.values():
        for _ in range(a.warmup):
            out = fn()
        torch.npu.synchronize()
        del out
    rng = random.Random(1234)
    for _ in range(a.repeats):
        names = list(funcs)
        rng.shuffle(names)
        for name in names:
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            torch.npu.synchronize()
            t = time.perf_counter()
            begin.record()
            for _ in range(a.iters):
                out = funcs[name]()
            end.record()
            torch.npu.synchronize()
            samples[name][1].append((time.perf_counter()-t)*1e6/a.iters)
            samples[name][0].append(begin.elapsed_time(end)*1000/a.iters)
            del out
    return {k: (statistics.median(v[0]), statistics.median(v[1]))
            for k, v in samples.items()}


def print_times(title, times):
    print('\n'+title, flush=True)
    print(f' {"method / stage":35s} {"event_us":>12s} {"wall_us":>12s}', flush=True)
    for name, (ev, wall) in times.items():
        print(f' {name:35s} {ev:12.3f} {wall:12.3f}', flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='npu:0')
    p.add_argument('--group', type=int, choices=[128], default=128)
    p.add_argument('--hif8-max', type=float, default=15.0)
    p.add_argument('--std', type=float, default=.02)
    p.add_argument('--shapes', default='128x128,1024x1024,48x512x2560,48x2560x1024')
    p.add_argument('--max-numel', type=int, default=125829120)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iters', type=int, default=30)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--memory', action='store_true', help='Extra separate peak allocated-memory pass')
    a = p.parse_args()
    if min(a.max_numel, a.warmup, a.iters, a.repeats) <= 0:
        p.error('counts must be positive')
    if any(not math.isfinite(v) or v <= 0 for v in (a.std, a.hif8_max)):
        p.error('std/hif8-max must be finite and positive')
    if not torch.npu.is_available():
        raise RuntimeError('Ascend NPU required')
    torch.npu.set_device(a.device)
    print(f'torch={torch.__version__} torch_npu={torch_npu.__version__} '
          f'device={torch.npu.get_device_name()} HiF8_G128 gamma=3', flush=True)
    print('Eager only. Each complete path uses SAME cube + native quant. '
          'Only the decode/inverse method changes.', flush=True)
    decoded_cpu, t256, t65536 = make_tables(a.device)

    # Small feature probes before large inputs. Native FP32 is OPTIONAL.
    probe = torch.linspace(-.1, .1, 8*a.group, device=a.device).reshape(-1, a.group)
    pq, ps = quant(probe, a.group, a.hif8_max)
    expected = decoded_cpu.double()[pq.cpu().long()]*ps.cpu().double().reshape(-1, 1)
    fp32_ok = False
    try:
        py = dq(pq, ps, torch.float32)
        torch.npu.synchronize()
        if py.dtype != torch.float32:
            raise RuntimeError(f'Requested FP32 but returned {py.dtype}')
        rel, _ = error(expected.float(), py.cpu())
        if rel > 1e-6:
            raise RuntimeError(f'FP32 DQ failed independent decode check: relL2={rel}')
        fp32_ok = True
        print('FP32_NATIVE_DQ PASS', flush=True)
        del py
    except Exception as exc:
        print('SKIP FP32 native DQ:', str(exc)[:800], flush=True)
        torch.npu.synchronize()  # Fatal/asynchronous device errors must stop the run.
    int32_ok = False
    try:
        out = inverse_code256(pq, ps, t256, torch.int32)
        torch.npu.synchronize()
        rel, _ = error(root(expected), out.cpu().double())
        if rel > 1e-5:
            raise RuntimeError('INT32 gather failed accuracy check')
        int32_ok = True
        print('INT32_INDEX PASS', flush=True)
        del out
    except Exception as exc:
        print('SKIP INT32 gather:', str(exc)[:500], flush=True)
        torch.npu.synchronize()
    del probe, pq, ps
    summary = []
    for si, spec in enumerate(a.shapes.split(',')):
        shape = tuple(int(v) for v in spec.split('x'))
        if not shape or min(shape) <= 0:
            raise ValueError('Invalid shape: '+spec)
        n = math.prod(shape)
        if n > a.max_numel:
            print('SKIP size:', spec, flush=True)
            continue
        torch.manual_seed(1234+si)
        x = torch.randn(shape, device=a.device)*a.std
        x.flatten()[::4096] = 0
        flat = x.flatten()
        pad = (-n) % a.group
        if pad:
            flat = torch.cat((flat, flat.new_zeros(pad)))
        g = flat.reshape(-1, a.group)
        q, s = quant(g, a.group, a.hif8_max)
        methods = {
            'A_BF16_pow': lambda qq, ss: inverse_bf16_pow(qq, ss),
            'B_BF16_LUT65536': lambda qq, ss: inverse_bf16_lut(qq, ss, t65536),
            'D_code256_int64': lambda qq, ss: inverse_code256(qq, ss, t256, torch.int64),
        }
        if fp32_ok:
            methods['C_FP32_pow'] = inverse_fp32_pow
        if int32_ok:
            methods['E_code256_int32'] = lambda qq, ss: inverse_code256(qq, ss, t256, torch.int32)
        print(f'\nSHAPE={spec} elements={n:,} input_FP32_MiB={4*n/2**20:.3f}', flush=True)
        print(f'Unfused index buffers: INT64={8*q.numel()/2**20:.3f} MiB, '
              f'INT32={4*q.numel()/2**20:.3f} MiB; LUT256 does not eliminate them.', flush=True)
        baseline = methods['A_BF16_pow'](q, s)
        # Small independent FP64 reference: code value * FP32 scale, then cube root.
        count = min(q.shape[0], 64)
        qq, ss = q[:count], s[:count]
        reference = root(decoded_cpu.double()[qq.cpu().long()]*ss.cpu().double().reshape(-1, 1))
        for name, fn in methods.items():
            got = fn(q, s)
            rel_base, mx_base = error(baseline, got)
            rel_input, _ = error(x, got.flatten()[:n].reshape(shape))
            rel_ref, mx_ref = error(reference, fn(qq, ss).cpu().double())
            print(f' CHECK {name:22s} vs_BF16_baseline={rel_base:.6e} '
                  f'maxAbs={mx_base:.6e} vs_input={rel_input:.6e} '
                  f'vs_FP64_sample={rel_ref:.6e} sampleMaxAbs={mx_ref:.6e}', flush=True)
            del got
        del baseline, reference, qq, ss

        # Every component gets prebuilt input; no earlier stage inside its timer.
        yb = dq(q, s, torch.bfloat16)
        yf = yb.float()
        idx_b = bf16_indices(yb)
        idx64 = q.to(torch.int64)
        roots = lookup(t256, idx64)
        sr = s.pow(1.0/3.0).reshape(-1, 1)
        multiply_buffer = torch.empty_like(roots)
        components = {
            'native_DQ_BF16': lambda: dq(q, s, torch.bfloat16),
            'A_cast_BF16_FP32': lambda: yb.float(),
            'A_inverse_math_FP32': lambda: root(yf),
            'B_make_BF16_index64': lambda: bf16_indices(yb),
            'B_lookup_65536': lambda: lookup(t65536, idx_b),
            'D_make_code_index64': lambda: q.to(torch.int64),
            'D_lookup_256': lambda: lookup(t256, idx64),
            'D_group_scale_root': lambda: s.pow(1.0/3.0),
            'D_group_multiply_out': lambda: torch.mul(roots, sr, out=multiply_buffer),
        }
        if fp32_ok:
            components['native_DQ_FP32'] = lambda: dq(q, s, torch.float32)
        if int32_ok:
            idx32 = q.to(torch.int32)
            components['E_make_code_index32'] = lambda: q.to(torch.int32)
            components['E_lookup_256'] = lambda: lookup(t256, idx32)
        print_times('TABLE 1: INDEPENDENT COMPONENTS (do not sum as end-to-end)',
                    benchmark(components, a))
        decode_funcs = {name: (lambda fn=fn: fn(q, s)) for name, fn in methods.items()}
        times = benchmark(decode_funcs, a)
        print_times('TABLE 2: COMPLETE DECODE + INVERSE (same stored q/scale)', times)
        def roundtrip(fn):
            qq, ss = quant(g, a.group, a.hif8_max)
            return fn(qq, ss).flatten()[:n].reshape(shape)
        rt_funcs = {name: (lambda fn=fn: roundtrip(fn)) for name, fn in methods.items()}
        rt_times = benchmark(rt_funcs, a)
        print_times('TABLE 3: COMPLETE cube + Q + DECODE + INVERSE', rt_times)
        for name in methods:
            d, rt = times[name][1], rt_times[name][1]
            summary.append((spec, name, d, times['A_BF16_pow'][1]/d,
                            rt, rt_times['A_BF16_pow'][1]/rt))
        if a.memory:
            print('MEMORY: separate warmed pass; delta peak allocated, not total/reserved memory.', flush=True)
            for name, fn in decode_funcs.items():
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats()
                before = torch.npu.memory_allocated()
                out = fn()
                torch.npu.synchronize()
                delta = torch.npu.max_memory_allocated()-before
                print(f' MEMORY {name:22s} extra_peak_MiB={delta/2**20:.3f} '
                      '(includes returned FP32 output)', flush=True)
                del out
        del components, decode_funcs, rt_funcs, methods
        del x, flat, g, q, s, yb, yf, idx_b, idx64, roots, sr, multiply_buffer
        if int32_ok:
            del idx32
        torch.npu.synchronize()
    print('\nSUMMARY: speedups vs A_BF16_pow; times=wall_us', flush=True)
    for spec, name, d, dx, rt, rx in summary:
        print(f' {spec:18s} {name:22s} decode={d:11.3f} {dx:6.3f}x '
              f'roundtrip={rt:11.3f} {rx:6.3f}x', flush=True)
    print('Done. No result files written. This does not test Muon updates or training loss.', flush=True)


if __name__ == '__main__':
    main()
