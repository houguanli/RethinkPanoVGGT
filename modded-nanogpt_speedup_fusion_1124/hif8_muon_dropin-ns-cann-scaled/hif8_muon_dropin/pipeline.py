"""Opt-in bucket pipelines; communication and NS math remain owned by Pangu."""


def momentum_bucket_pipeline(optimizer):
    """Plain Muon: produce the next bucket beside existing communication/NS.

    All gradients must be finalized before step(), as in the original optimizer.
    This is not a backward hook and does not overlap a bucket with its own
    gradient reduction. One producer stream, at most one lookahead bucket.
    """
    import torch
    runtime = optimizer._hif8_runtime
    if runtime.config["runtime"]["submit_mode"] != "native_queue":
        raise ValueError("momentum overlap requires native-queue submission")
    if optimizer.virtual_allocator is not None:
        raise ValueError("momentum overlap does not support virtual_allocator")
    plans = ({key: [] for key in optimizer.gbuf_bucket_boundary_map}
             if optimizer.distributed_mode else {})
    groups, device = [], None
    for gi, group in enumerate(optimizer.param_groups):
        if not group.get("use_muon", False):
            continue
        groups.append(group)
        for pi, parameter in enumerate(group["params"]):
            gradient = parameter.grad
            if gradient is None:
                raise ValueError("Gradient cannot be None")
            if gradient.device.type != "npu" or (device is not None and gradient.device != device):
                raise ValueError("momentum overlap requires gradients on a single NPU per optimizer")
            if not optimizer.distributed_mode and gradient.dim() < 2:
                raise ValueError("In non-distributed mode, gradient must have dimension >= 2")
            device = gradient.device
            if optimizer.distributed_mode:
                meta = optimizer.dist_metas[parameter]
                key = (meta.gbuf_index, meta.bucket_index)
            else:
                key = (gi, pi)  # Independent local matrices form local-only buckets.
            plans.setdefault(key, []).append((gi, pi, group, parameter, gradient))
    for group in groups:
        group["step"] = group.get("step", 0) + 1
    if device is None:
        if not optimizer.distributed_mode or not plans:
            optimizer._update_adamw_params()
            return
        # Empty local shards must still participate in bucket collectives.
        device = torch.device("npu", torch.npu.current_device())
    main = torch.npu.current_stream(device)
    producer = getattr(runtime, "_momentum_stream", None)
    if producer is None:
        producer = runtime._momentum_stream = torch.npu.Stream(device=device)
    # Includes prior backward, gradient unscale/clip, and the previous step's
    # state accesses on the caller stream. Never read unfinished gradients.
    producer.wait_stream(main)
    keys = list(plans)
    prefetch = runtime.config.get("communication", {}).get("momentum_prefetch", "early")

    def submit(index):
        values = {}
        with torch.npu.stream(producer):
            for gi, pi, group, parameter, gradient in plans[keys[index]]:
                gradient.record_stream(producer)
                values[parameter] = runtime.prepare_momentum(
                    optimizer.state[parameter], gradient, beta=group["momentum"],
                    nesterov=group["nesterov"], step=group["step"],
                    context={"optimizer": "Muon", "group": gi, "parameter": pi})
            ready = torch.npu.Event()
            ready.record(producer)
            # Packing and collective launch also use this stream. HCCL waits
            # for this bucket's producer, while the caller can run prior NS
            # without waiting for the lookahead bucket to become ready.
            ctx = None
            if optimizer.distributed_mode:
                ctx = optimizer._prepare_comm_context(keys[index], values)
                if ctx.comm_type == "all_gather":
                    optimizer._launch_allgather_comm(ctx)
                elif ctx.comm_type == "all_to_all":
                    optimizer._launch_alltoall_comm(ctx)
                else:
                    raise ValueError("unsupported Muon communication type: " + ctx.comm_type)
        return keys[index], ctx, values, ready

    def finish(previous):
        key, ctx, values, ready = previous
        main.wait_event(ready)
        for value in values.values():
            value.record_stream(main)
        if ctx is not None:
            if ctx.handle is not None:
                ctx.handle.wait()
                ctx.handle = None
            if ctx.comm_type == "all_gather":
                values = optimizer._complete_allgather_comm(ctx)
            elif ctx.comm_type == "all_to_all":
                values = optimizer._complete_alltoall_comm(ctx)
            else:
                raise ValueError("unsupported Muon communication type: " + ctx.comm_type)
        optimizer._apply_newtonschulz_update_per_buffer(key if optimizer.distributed_mode else None, values)

    try:
        pending = submit(0)
        for index in range(len(keys)):
            # Only this stream writes momentum; no concurrent producer
            # launches or shared-workspace reuse on different streams.
            lookahead = None
            if prefetch == "ns_ready" and index + 1 < len(keys):
                launched = False
                def on_ns_ready():
                    nonlocal lookahead, launched
                    if launched:
                        return
                    # Prevent the lookahead's AIV work from running before
                    # current NS normalization/contiguity on the caller stream.
                    # This event is before the first Gram matmul, not after NS.
                    gate = torch.npu.Event()
                    gate.record(main)
                    producer.wait_event(gate)
                    lookahead = submit(index + 1)
                    launched = True
                previous_hook = getattr(runtime, "_on_ns_matmul_ready", None)
                runtime._on_ns_matmul_ready = on_ns_ready
                try:
                    finish(pending)
                finally:
                    runtime._on_ns_matmul_ready = previous_hook
                # Empty owner buckets have no local NS, but must still issue
                # the next original collective and keep its original order.
                if not launched:
                    lookahead = submit(index + 1)
            else:
                lookahead = submit(index + 1) if index + 1 < len(keys) else None
                finish(pending)
            pending = lookahead
        optimizer._update_adamw_params()
        runtime.counts["pipeline.plain_muon.step"] += 1
        runtime.counts["pipeline.plain_muon.bucket"] += len(keys)
    finally:
        # Commit all q/scale writes to the caller stream before checkpoint,
        # zero_grad or the next step. Timing the caller stream includes tail.
        main.wait_stream(producer)


def allgather_ns_pipeline(optimizer, param_batches, dp_group, group_key):
    import torch.distributed as dist
    if dist.get_world_size(optimizer.tp_group) != 1 or optimizer.comm_strategy != "all_gather":
        raise ValueError("AllGather/NS overlap currently requires FsdpMuon all_gather and TP=1")
    count = len(param_batches)
    if count == 0:
        return
    rank, world_size = dist.get_rank(dp_group), dp_group.size()
    updates = {}
    outputs, handles = optimizer._launch_muon_allgather_comm(param_batches[0], dp_group, async_op=True)
    for index in range(count):
        if handles is not None:
            for handle in handles:
                if handle is not None:
                    handle.wait()
        # The next batch owns independent buffers. Issue its existing
        # collective before enqueuing NS for this completed batch.
        next_outputs, next_handles = None, None
        if index + 1 < count:
            next_outputs, next_handles = optimizer._launch_muon_allgather_comm(
                param_batches[index + 1], dp_group, async_op=True)
        if outputs is not None and index % world_size == rank:
            updates[index] = optimizer._apply_newtonschulz_update_optimized(
                group_key, outputs, allgather_groups=dp_group, clear_inputs=True,
                return_update_map=True, skip_local_update=True)
        else:
            updates[index] = None
        outputs, handles = next_outputs, next_handles
    # Same owner assignment and same update-broadcast phase as the source.
    optimizer._broad_cast_batch_updates(param_batches, updates, dp_group, group_key)
