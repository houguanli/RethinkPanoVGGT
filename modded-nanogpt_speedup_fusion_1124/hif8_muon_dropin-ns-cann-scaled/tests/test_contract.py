"""Host-only API/control checks. No numerical reference or performance on CPU."""

import ast
from copy import deepcopy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hif8_muon_dropin.config import load_config
from hif8_muon_dropin.install import deploy, restore


class ConfigurationTests(unittest.TestCase):
    def test_presets_and_unknown_keys(self):
        for path in (ROOT / "configs").glob("*.json"):
            self.assertEqual(load_config(path)["master"]["storage"], "fp32")
        with self.assertRaises(ValueError):
            load_config({"momentum": {"gama": 2.5}})

    def test_invalid_parameters(self):
        for override in ({"gamma": 0.5}, {"gamma": float("nan")}, {"m": 32769},
                         {"group_size": True}, {"group_size": 0}, {"warmup_steps": -1}):
            with self.assertRaises(ValueError):
                load_config({"momentum": override})
        with self.assertRaises(ValueError):
            load_config({"master": {"storage": "hif8"}})

    def test_pertensor_ignores_group(self):
        config = load_config({"momentum": {"quant_mode": "pertensor", "group_size": -999}})
        self.assertIsNone(config["momentum"]["group_size"])

    def test_environment_and_explicit_priority(self):
        with patch.dict(os.environ, {"HIF8_MUON_STATE": "1", "HIF8_MUON_GROUP_SIZE": "32"}, clear=True):
            self.assertEqual(load_config()["momentum"]["backend"], "native_hif8")
            self.assertEqual(load_config({})["momentum"]["backend"], "original")


class NormalizeAdapter(ast.NodeTransformer):
    def visit_If(self, node):
        guard = ast.parse('self._hif8_runtime.config["communication"]["overlap_momentum"]', mode="eval").body
        if ast.dump(node.test) == ast.dump(guard):
            expected = ast.parse('return momentum_bucket_pipeline(self)').body[0]
            if len(node.body) != 1 or ast.dump(node.body[0]) != ast.dump(expected) or node.orelse:
                raise AssertionError("unexpected plain-Muon overlap dispatch")
            return None
        return self.generic_visit(node)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "_muon_local_device":
            return ast.parse("torch.cuda.current_device()", mode="eval").body
        if isinstance(node.func, ast.Attribute) and node.func.attr == "newton_schulz":
            node.func = ast.Name(id="zeropower_via_newtonschulz5", ctx=ast.Load())
        return node


class OptimizerContractTests(unittest.TestCase):
    def test_generation_is_reproducible(self):
        spec = importlib.util.spec_from_file_location("generate_dropin", ROOT / "scripts/generate_dropin.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _, generated = module.generate()
        self.assertEqual(generated, (ROOT / "moun_companding_complete.py").read_text())
        self.assertEqual(generated, (ROOT / "hif8_muon_dropin/replacement/moun_companding_complete.py").read_text())

    def test_existing_communication_and_updates_are_preserved(self):
        old = ast.parse((ROOT / "upstream/moun_companding_complete.py").read_text())
        new = ast.parse((ROOT / "moun_companding_complete.py").read_text())
        classes = lambda tree: {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        for name in ("Muon", "FsdpMuon"):
            old_methods = {n.name: n for n in classes(old)[name].body if isinstance(n, ast.FunctionDef)}
            new_methods = {n.name: n for n in classes(new)[name].body if isinstance(n, ast.FunctionDef)}
            self.assertEqual(set(old_methods), set(new_methods))
            self.assertEqual(ast.dump(old_methods["__init__"].args), ast.dump(new_methods["__init__"].args))
            for method_name, method in old_methods.items():
                if method_name in {"__init__", "_update_muon_momentum", "_broadcast_state_fused",
                                   "_launch_muon_batched_allgather_ns_update"}:
                    continue
                normalized = NormalizeAdapter().visit(deepcopy(new_methods[method_name]))
                self.assertEqual(ast.dump(method), ast.dump(normalized), name + "." + method_name)
        globals_old = {n.name: n for n in old.body if isinstance(n, ast.FunctionDef)}
        globals_new = {n.name: n for n in new.body if isinstance(n, ast.FunctionDef)}
        for name in globals_old:
            if name == "zeropower_via_newtonschulz5":
                self.assertEqual([arg.arg for arg in globals_new[name].args.args],
                                 ["G", "steps", "scaled_add_matmul"])
                self.assertEqual(ast.literal_eval(globals_new[name].args.defaults[0]), None)
                continue
            self.assertEqual(ast.dump(globals_old[name]), ast.dump(globals_new[name]), name)
        self.assertNotIn("_hif8_shadow_buf", (ROOT / "moun_companding_complete.py").read_text())


class DeploymentTests(unittest.TestCase):
    def test_atomic_install_idempotency_and_restore(self):
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "muon.py"
            original = (ROOT / "upstream/moun_companding_complete.py").read_bytes()
            target.write_bytes(original)
            record = deploy(target)
            self.assertEqual(Path(record["backup"]).read_bytes(), original)
            self.assertEqual(deploy(target)["status"], "already_installed")
            restore(target)
            self.assertEqual(target.read_bytes(), original)

    def test_preserve_source_drift_and_post_install_edits(self):
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "muon.py"
            target.write_text("class Muon: pass\n")
            with self.assertRaises(ValueError):
                deploy(target)
            deploy(target, allow_source_drift=True)
            target.write_text(target.read_text() + "\n# user edit\n")
            with self.assertRaises(ValueError):
                restore(target)
            self.assertTrue(target.read_text().endswith("# user edit\n"))


class PipelineOrderTests(unittest.TestCase):
    def test_issue_next_then_ns_and_keep_owner_assignment(self):
        from hif8_muon_dropin.pipeline import allgather_ns_pipeline
        trace = []
        class Group:
            def size(self):
                return 2
        class Work:
            def __init__(self, index):
                self.index = index
            def wait(self):
                trace.append(("wait", self.index))
        class Optimizer:
            tp_group = object()
            comm_strategy = "all_gather"
            def _launch_muon_allgather_comm(self, batch, group, async_op):
                trace.append(("gather", batch))
                return {"batch": batch}, [Work(batch)]
            def _apply_newtonschulz_update_optimized(self, key, outputs, **kwargs):
                trace.append(("ns", outputs["batch"]))
                return {"batch": outputs["batch"]}
            def _broad_cast_batch_updates(self, batches, updates, group, key):
                trace.append(("broadcast", sorted(k for k, v in updates.items() if v is not None)))
        torch = types.ModuleType("torch")
        torch.__path__ = []
        distributed = types.ModuleType("torch.distributed")
        distributed.get_world_size = lambda group: 1
        distributed.get_rank = lambda group: 0
        torch.distributed = distributed
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": distributed}):
            allgather_ns_pipeline(Optimizer(), [0, 1, 2], Group(), 0)
        self.assertEqual(trace, [("gather", 0), ("wait", 0), ("gather", 1), ("ns", 0),
                                 ("wait", 1), ("gather", 2), ("wait", 2), ("ns", 2),
                                 ("broadcast", [0, 2])])


if __name__ == "__main__":
    unittest.main()
