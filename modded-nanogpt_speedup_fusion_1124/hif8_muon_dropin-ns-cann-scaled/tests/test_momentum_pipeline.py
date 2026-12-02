"""Host control-only checks: compare actual collective order against supplied step()."""

import ast
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class MomentumPipelineControlTests(unittest.TestCase):
    def test_collective_order_empty_bucket_and_group_step(self):
        from hif8_muon_dropin.pipeline import momentum_bucket_pipeline
        old_tree = ast.parse((ROOT / "upstream/moun_companding_complete.py").read_text())
        old_class = next(node for node in old_tree.body if isinstance(node, ast.ClassDef) and node.name == "Muon")
        step = next(node for node in old_class.body if isinstance(node, ast.FunctionDef) and node.name == "step")
        step.decorator_list = []
        scope = {}
        exec(compile(ast.Module(body=[step], type_ignores=[]), "supplied-step-control", "exec"), scope)
        device = types.SimpleNamespace(type="npu", index=0)

        class Value:
            def __init__(self):
                self.device = device
            def record_stream(self, stream):
                pass

        class Stream:
            def wait_stream(self, stream):
                pass
            def wait_event(self, event):
                pass

        class Event:
            def record(self, stream):
                pass

        main = Stream()
        fake_torch = types.SimpleNamespace(npu=types.SimpleNamespace(
            current_stream=lambda device: main, Stream=lambda **kwargs: Stream(),
            stream=lambda stream: nullcontext(), Event=Event))

        def make(strategy="early"):
            trace = []
            params = [type("Parameter", (), {"grad": Value()})() for _ in range(3)]
            keys = [(0, i) for i in range(4)]  # Bucket 1 has no local parameters.
            locations = dict(zip(params, (0, 2, 3)))
            plans = {key: {p: Value() for p in params if locations[p] == key[1]} for key in keys}
            runtime = types.SimpleNamespace(config={"runtime": {"submit_mode": "native_queue"},
                "communication": {"momentum_prefetch": strategy}}, counts=Counter(),
                prepare_momentum=lambda state, gradient, **kwargs: Value())
            optimizer = types.SimpleNamespace(_hif8_runtime=runtime, virtual_allocator=None, distributed_mode=True,
                gbuf_bucket_boundary_map=dict.fromkeys(keys),
                dist_metas={p: types.SimpleNamespace(gbuf_index=0, bucket_index=locations[p]) for p in params},
                param_groups=[{"use_muon": True, "step": 7, "params": params, "momentum": .95, "nesterov": True}],
                state=defaultdict(dict))
            def update():
                optimizer.param_groups[0]["step"] += 1
                return plans
            optimizer._update_muon_momentum = update
            def prepare(key, values):
                kind = "all_gather" if key[1] == 2 else "all_to_all"
                return types.SimpleNamespace(key=key, ns_inputs=values, comm_type=kind,
                    handle=types.SimpleNamespace(wait=lambda: trace.append(("wait", key))))
            optimizer._prepare_comm_context = prepare
            optimizer._launch_allgather_comm = lambda ctx: trace.append(("all_gather", ctx.key))
            optimizer._launch_alltoall_comm = lambda ctx: trace.append(("all_to_all", ctx.key))
            def complete(ctx):
                trace.append(("complete", ctx.key))
                return ctx.ns_inputs
            optimizer._complete_allgather_comm = optimizer._complete_alltoall_comm = complete
            def ns_update(key, values):
                if strategy == "ns_ready":
                    trace.append(("NS_prepare", key))
                    hook = getattr(runtime, "_on_ns_matmul_ready", None)
                    if values and hook is not None:
                        trace.append(("NS_ready", key))
                        hook()
                trace.append(("NS_update", key))
            optimizer._apply_newtonschulz_update_per_buffer = ns_update
            optimizer._update_adamw_params = lambda: trace.append(("AdamW",))
            return optimizer, trace
        original, expected = make()
        candidate, actual = make()
        scope["step"](original)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            momentum_bucket_pipeline(candidate)
        self.assertEqual(actual, expected)
        self.assertEqual(candidate.param_groups[0]["step"], original.param_groups[0]["step"])
        self.assertEqual(candidate._hif8_runtime.counts["pipeline.plain_muon.bucket"], 4)
        gated, gated_trace = make("ns_ready")
        with patch.dict(sys.modules, {"torch": fake_torch}):
            momentum_bucket_pipeline(gated)
        for names in ({"all_gather", "all_to_all"}, {"NS_update"}):
            self.assertEqual([row for row in gated_trace if row[0] in names],
                             [row for row in expected if row[0] in names])
        self.assertLess(gated_trace.index(("NS_ready", (0, 0))), gated_trace.index(("all_to_all", (0, 1))))
        # Empty bucket1 has no NS callback: it must still launch bucket2.
        self.assertLess(gated_trace.index(("NS_update", (0, 1))), gated_trace.index(("all_gather", (0, 2))))
        self.assertEqual(gated.param_groups[0]["step"], original.param_groups[0]["step"])
        self.assertIsNone(gated._hif8_runtime._on_ns_matmul_ready)


if __name__ == "__main__":
    unittest.main()
