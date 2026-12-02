"""Host metadata-only path summary: reject any attempt to read tensor values."""

import ast
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import types
import unittest


class PathSummaryTests(unittest.TestCase):
    def test_actual_deltas_instance_identity_and_metadata_only(self):
        source = Path(__file__).resolve().parents[1] / "hif8_muon_dropin/checkpoint.py"
        tree = ast.parse(source.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OptimizerStateMixin")
        function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_hif8_path_summary")
        records = []
        logger = types.SimpleNamespace(warning=lambda fmt, data: records.append(json.loads(data)))
        scope = {"Counter": Counter, "deepcopy": deepcopy, "json": json, "local_tensor": lambda x: x,
                 "logging": types.SimpleNamespace(getLogger=lambda name: logger), "__name__": __name__,
                 "__version__": "control-test"}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), scope)

        class Gradient:
            shape, dtype = (129,), "torch.float32"
            def numel(self): return 129
            def is_contiguous(self): return True
            def __getattr__(self, name): raise AssertionError("tensor values/unsupported operation read: " + name)

        parameter = types.SimpleNamespace(grad=Gradient())
        runtime = types.SimpleNamespace(config={"diagnostics": {"path_summary_steps": 2}},
            counts=Counter({"momentum.native_hif8": 3, "fallback:tail": 3}), _warnings={"tail"}, _producer=None)
        optimizer = types.SimpleNamespace(_hif8_runtime=runtime, param_groups=[{"use_muon": True, "params": [parameter]}])
        fn = scope["_hif8_path_summary"]
        fn(optimizer, optimizer, (), {})
        runtime.counts["momentum.native_hif8"] += 1
        fn(optimizer, optimizer, (), {})
        fn(optimizer, optimizer, (), {})
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["optimizer_instance"], hex(id(optimizer)))
        self.assertEqual(records[1]["actual_call_delta"], {"momentum.native_hif8": 1})
        self.assertEqual(records[0]["gradient_layouts"][0]["layout_shape_dtype_contiguous_numel_tail"],
                         [[129], "torch.float32", True, 129, 1])


if __name__ == "__main__":
    unittest.main()
