"""Host AST/control checks only; numerical checks live in ns-check on an NPU."""

import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hif8_muon_dropin.config import load_config


class StripDiagnostics(ast.NodeTransformer):
    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == "check":
            return None
        # Only the explicit scheduling callback is excluded; retain every
        # tensor/arithmetic statement and the existing supplied reference.
        if ast.dump(node.test) == ast.dump(ast.parse("before_matmul is not None", mode="eval").body):
            return None
        return self.generic_visit(node)

    def visit_For(self, node):
        if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "enumerate":
            node.target = node.target.elts[1]
            node.iter = node.iter.args[0]
        return self.generic_visit(node)


class ScaledNsContractTests(unittest.TestCase):
    def test_supplied_arithmetic_and_coefficient_placement_are_preserved(self):
        def function(path):
            return next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef))
        supplied = function(ROOT / "upstream/pangu_scaled_ns.py")
        implementation = StripDiagnostics().visit(deepcopy(function(ROOT / "hif8_muon_dropin/pangu_ns.py")))
        implementation.args = deepcopy(supplied.args)
        # Ignore only the supplied docstring; compare every arithmetic statement.
        self.assertEqual([ast.dump(node) for node in supplied.body[1:]],
                         [ast.dump(node) for node in implementation.body])
        self.assertEqual((ROOT / "upstream/pangu_scaled_ns.py").read_bytes(),
                         (ROOT / "hif8_muon_dropin/replacement/pangu_scaled_ns_reference.py").read_bytes())

    def test_matched_presets_isolate_momentum_backend(self):
        fp32 = load_config(ROOT / "configs/fp32_cann_scaled.json")
        hif8 = load_config(ROOT / "configs/hif8_cann_scaled.json")
        self.assertEqual(fp32["ns"]["backend"], "cann_scaled")
        self.assertEqual(fp32["momentum"]["backend"], "fused_fp32")
        self.assertEqual(hif8["momentum"]["backend"], "fused_hif8")
        hif8["momentum"]["backend"] = "fused_fp32"
        self.assertEqual(fp32, hif8)
        self.assertEqual(load_config({})["ns"]["backend"], "original")
        gated = load_config(ROOT / "configs/hif8_cann_scaled_ns_ready.json")
        self.assertEqual(gated["communication"]["momentum_prefetch"], "ns_ready")
        with self.assertRaises(ValueError):
            load_config({"communication": {"momentum_prefetch": "ns_ready"}})

    def test_doctor_checks_vendor_only_when_selected_and_never_probes(self):
        from hif8_muon_dropin.__main__ import doctor
        modules = {}
        for name in ("torch", "torch_npu", "cann_ops_nn"):
            module = types.ModuleType(name)
            module.__file__, module.__version__ = __file__, "contract-test"
            modules[name] = module
        def forbidden_probe(*args, **kwargs):
            raise AssertionError("doctor must not execute a vendor kernel")
        modules["cann_ops_nn"].fused_matmul = forbidden_probe
        with patch.dict(sys.modules, modules):
            result = doctor(load_config({"ns": {"backend": "cann_scaled"}}))
            self.assertTrue(result["ready"])
            self.assertFalse(result["npu_executed"])
            self.assertIn("pending", result["checks"]["cann_ops_nn"]["scale_add_probe"])
            self.assertNotIn("cann_ops_nn", doctor(load_config({}))["checks"])
        with patch.dict(sys.modules, dict(modules, cann_ops_nn=None)):
            result = doctor(load_config({"ns": {"backend": "cann_scaled"}}))
            self.assertFalse(result["ready"])
            self.assertIn("error", result["checks"]["cann_ops_nn"])


if __name__ == "__main__":
    unittest.main()
