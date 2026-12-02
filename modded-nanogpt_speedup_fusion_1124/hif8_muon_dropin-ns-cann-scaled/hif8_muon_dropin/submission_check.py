"""NPU-only equality checks for direct versus native-queue submission."""


def compare_submissions(context, report, steps=500):
    import torch
    from .runtime import MuonRuntime
    section = report["submission_check"] = {"steps": steps, "shape": [32, 128], "cases": []}
    for backend in ("fused_fp32", "fused_hif8"):
        runtimes = [MuonRuntime({"momentum": {"backend": backend},
                                "runtime": {"fallback": "error", "submit_mode": mode}})
                    for mode in ("direct", "native_queue")]
        states = [{}, {}]
        gradient = torch.randn((32, 128), dtype=torch.float32, device="npu:0") * .01
        for step in range(1, steps + 1):
            if step % 17 == 0:
                gradient.neg_()
            outputs = [context.call("submission:" + mode, lambda r=runtime, s=state: r.prepare_momentum(
                s, gradient, beta=.95, nesterov=True, step=step))
                for mode, runtime, state in zip(("direct", "native_queue"), runtimes, states)]
            if step <= 3 or step % 50 == 0 or step == steps:
                metrics = {"ns_input": context.metrics("submission:metrics", outputs[1], outputs[0])}
                for key, value in states[0].items():
                    if isinstance(value, torch.Tensor):
                        metrics[key] = context.metrics("submission:metrics", states[1][key], value)
                section["cases"].append({"backend": backend, "step": step, "metrics": metrics})
                if not all(value["finite"] and value["equal"] for value in metrics.values()):
                    raise AssertionError("native queue changed producer values: " + str(section["cases"][-1]))
        # Exercise many unsynchronized native ops/custom launches in one chain.
        # One measured invocation is this entire chain, with eviction before it.
        burst_states = [{}, {}]
        def burst(runtime, state):
            for step in range(1, 17):
                varied = gradient * (1.0 + step * .01)
                output = runtime.prepare_momentum(state, varied, beta=.95, nesterov=True, step=step)
                output = output + 0  # Native operation after the custom task.
            return output
        outputs = [context.call("submission:burst:" + mode, lambda r=runtime, s=state: burst(r, s))
                   for mode, runtime, state in zip(("direct", "native_queue"), runtimes, burst_states)]
        equality = context.metrics("submission:burst_metrics", outputs[1], outputs[0])
        if not equality["finite"] or not equality["equal"]:
            raise AssertionError("native/custom FIFO ordering failed in asynchronous burst")
        for key, value in burst_states[0].items():
            if isinstance(value, torch.Tensor):
                metrics = context.metrics("submission:burst_metrics", burst_states[1][key], value)
                if not metrics["finite"] or not metrics["equal"]:
                    raise AssertionError("state differs after asynchronous submission burst: " + key)
        section.setdefault("bursts", []).append({"backend": backend, "steps": 16, "metrics": equality})
        section.setdefault("runtime_reports", []).extend(runtime.report() for runtime in runtimes)
        print("SUBMISSION_EQUAL", backend, steps, "and asynchronous burst", flush=True)
