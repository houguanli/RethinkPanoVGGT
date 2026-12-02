"""Generate the replacement from the exact supplied optimizer; no hand-copied communication code."""

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MUON_MOMENTUM = '''    def _update_muon_momentum(self):
        """Preserve bucket routing; delegate only local momentum/NS-input work."""
        outputs = ({key: {} for key in self.gbuf_bucket_boundary_map}
                   if self.distributed_mode else {"Full": {}})
        for group_index, group in enumerate(self.param_groups):
            if not group.get("use_muon", False):
                continue
            step = group.get("step", 0) + 1
            group["step"] = step
            for parameter_index, parameter in enumerate(group["params"]):
                gradient = parameter.grad
                if gradient is None:
                    raise ValueError("Gradient cannot be None")
                if not (self.distributed_mode or gradient.dim() >= 2):
                    raise ValueError("In non-distributed mode, gradient must have dimension >= 2")
                ns_input = self._hif8_runtime.prepare_momentum(
                    self.state[parameter], gradient, beta=group["momentum"],
                    nesterov=group["nesterov"], step=step, allocator=self.virtual_allocator,
                    context={"optimizer": "Muon", "group": group_index, "parameter": parameter_index})
                key = "Full"
                if self.distributed_mode:
                    meta = self.dist_metas[parameter]
                    key = (meta.gbuf_index, meta.bucket_index)
                outputs.setdefault(key, {})[parameter] = ns_input
        return outputs
'''

FSDP_MOMENTUM = '''    def _update_muon_momentum(self):
        """Keep HSDP ownership and FSDP routing; compress only local state."""
        un_shard_group_p_ns_map = defaultdict(dict)
        fsdp_group_p_ns_map = defaultdict(dict)
        for group_key, group in enumerate(self.param_groups):
            if not group.get("use_muon", False):
                continue
            step = group.get("step", 0) + 1
            group["step"] = step
            params = group["params"]
            if self.replicate_size > 1:
                assignment = self.replicate_param_assignment[group_key]
                params = [p for p in params if assignment.get(p, -1) == self.replicate_rank]
            for parameter_index, p in enumerate(params):
                if p.grad is None:
                    continue
                ns_input = self._hif8_runtime.prepare_momentum(
                    self.state[p], p.grad, beta=group["momentum"], nesterov=group["nesterov"], step=step,
                    context={"optimizer": "FsdpMuon", "group": group_key, "parameter": parameter_index})
                ns_input = to_local_if_dtensor(ns_input)
                is_sharded = self.is_dim0_sharded_by_dp(p, self.dp_group)
                not_allgather = getattr(p, "not_allgather", False)
                if not is_sharded or not_allgather:
                    un_shard_group_p_ns_map[group_key][p] = ns_input
                else:
                    fsdp_group_p_ns_map[group_key][p] = ns_input
        return un_shard_group_p_ns_map, fsdp_group_p_ns_map
'''

IMPORTS = '''from hif8_muon_dropin import MuonRuntime, OptimizerStateMixin
from hif8_muon_dropin.checkpoint import synchronize_replica_momentum
from hif8_muon_dropin.pipeline import allgather_ns_pipeline, momentum_bucket_pipeline
from hif8_muon_dropin.pangu_ns import zeropower_via_newtonschulz5 as _pangu_ns


def _muon_local_device(optimizer):
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            return to_local_if_dtensor(parameter).device
    return torch.device("cpu")
'''


def _after_docstring(source, node, addition):
    lines = source.splitlines(keepends=True)
    first = node.body[0]
    offset = first.end_lineno - node.lineno + 1 if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str) else 1
    lines.insert(offset, addition)
    return "".join(lines)


def generate():
    original = (ROOT / "upstream/moun_companding_complete.py").read_text()
    provenance = json.loads((ROOT / "SOURCE_PROVENANCE.json").read_text())
    if hashlib.sha256(original.encode()).hexdigest() != provenance["user_optimizer_sha256"]:
        raise ValueError("upstream source changed; review the new optimizer before regenerating")
    tree = ast.parse(original)
    lines = original.splitlines(keepends=True)
    edits = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "hif8_optimizer_state_companding":
            edits.append((node.lineno - 1, node.end_lineno, IMPORTS))
        if isinstance(node, ast.FunctionDef) and node.name == "zeropower_via_newtonschulz5":
            edits.append((node.lineno - 1, node.end_lineno, '''def zeropower_via_newtonschulz5(G, steps, scaled_add_matmul=None):
    """Original two-argument NS, or the supplied PanGu scaled-add path."""
    return _pangu_ns(G, steps, scaled_add_matmul)
'''))
        if not isinstance(node, ast.ClassDef) or node.name not in {"Muon", "FsdpMuon"}:
            continue
        for method in node.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            before = "".join(lines[method.lineno - 1:method.end_lineno])
            after = before
            if method.name == "_update_muon_momentum":
                after = MUON_MOMENTUM if node.name == "Muon" else FSDP_MOMENTUM
            elif method.name == "__init__" and node.name == "Muon":
                anchor = "        self.virtual_allocator = virtual_allocator\n"
                after = before[:before.index(anchor) + len(anchor)] + '''        self._hif8_runtime = MuonRuntime(ns_reference=zeropower_via_newtonschulz5)
        self.use_hif8_muon_state = self._hif8_runtime.compressed
        self.hif8_muon_group_size = self._hif8_runtime.config["momentum"]["group_size"]
        self.hif8_muon_warmup_steps = self._hif8_runtime.config["momentum"]["warmup_steps"]
        if self.use_hif8_muon_state and virtual_allocator is not None:
            raise ValueError("compressed momentum does not support virtual_allocator")
        if self._hif8_runtime.config["communication"]["overlap_allgather_ns"]:
            raise ValueError("overlap_allgather_ns applies only to FsdpMuon all_gather with TP=1")
        if self._hif8_runtime.config["communication"]["overlap_momentum"] and virtual_allocator is not None:
            raise ValueError("momentum overlap does not support virtual_allocator")
        self._hif8_setup_diagnostics()
'''
            elif method.name == "__init__" and node.name == "FsdpMuon":
                after = before.replace("        self.mode = mode\n", "        self.mode = mode\n        self._hif8_runtime = MuonRuntime(ns_reference=zeropower_via_newtonschulz5)\n", 1)
                after += '''
        if self._hif8_runtime.config["communication"]["overlap_allgather_ns"]:
            if self.comm_strategy != "all_gather" or dist.get_world_size(self.tp_group) != 1:
                raise ValueError("overlap_allgather_ns requires FsdpMuon all_gather and TP=1")
        if self._hif8_runtime.config["communication"]["overlap_momentum"]:
            raise ValueError("overlap_momentum currently applies only to plain Muon")
        self._hif8_setup_diagnostics()
'''
            elif method.name in {"_apply_newtonschulz_update_per_buffer", "_apply_newtonschulz_update_optimized"}:
                after = before.replace("zeropower_via_newtonschulz5(", "self._hif8_runtime.newton_schulz(")
            elif method.name == "_broadcast_state_fused":
                after = _after_docstring(before, method, '''        if is_muon and self._hif8_runtime.compressed:
            if self.replicate_size > 1:
                synchronize_replica_momentum(self)
            return
''')
            elif method.name == "_launch_muon_batched_allgather_ns_update":
                after = _after_docstring(before, method, '''        if self._hif8_runtime.config["communication"]["overlap_allgather_ns"]:
            return allgather_ns_pipeline(self, param_batches, dp_groups, group_key)
''')
            elif method.name == "step" and node.name == "Muon":
                after = _after_docstring(before, method, '''        if self._hif8_runtime.config["communication"]["overlap_momentum"]:
            return momentum_bucket_pipeline(self)
''')
            after = after.replace("torch.cuda.current_device()", "_muon_local_device(self)")
            if after != before:
                edits.append((method.lineno - 1, method.end_lineno, after.rstrip() + "\n"))
    for start, end, text in sorted(edits, reverse=True):
        lines[start:end] = [text]
    result = "".join(lines)
    for name in ("Muon", "FsdpMuon"):
        result = result.replace("class {}(torch.optim.Optimizer):".format(name),
                                "class {}(OptimizerStateMixin, torch.optim.Optimizer):".format(name), 1)
    ast.parse(result)
    return original, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    original, replacement = generate()
    paths = [ROOT / "moun_companding_complete.py", ROOT / "hif8_muon_dropin/replacement/moun_companding_complete.py"]
    for path in paths:
        if args.check:
            if not path.exists() or path.read_text() != replacement:
                raise SystemExit("generated replacement differs: " + str(path))
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(replacement)
    supplied_ns = (ROOT / "upstream/pangu_scaled_ns.py").read_text()
    expected_ns = json.loads((ROOT / "SOURCE_PROVENANCE.json").read_text())["supplied_scaled_ns"]["sha256"]
    if hashlib.sha256(supplied_ns.encode()).hexdigest() != expected_ns:
        raise SystemExit("supplied NS reference changed; review provenance before regenerating")
    ns_copy = ROOT / "hif8_muon_dropin/replacement/pangu_scaled_ns_reference.py"
    if args.check:
        if not ns_copy.is_file() or ns_copy.read_text() != supplied_ns:
            raise SystemExit("packaged supplied NS reference differs")
    else:
        ns_copy.write_text(supplied_ns)
    if not args.check:
        (ROOT / "docs/optimizer_changes.patch").write_text("".join(difflib.unified_diff(
            original.splitlines(keepends=True), replacement.splitlines(keepends=True),
            fromfile="a/moun_companding_complete.py", tofile="b/moun_companding_complete.py")))
    print("DROPIN_GENERATION_CHECKED" if args.check else "DROPIN_GENERATED")


if __name__ == "__main__":
    main()
