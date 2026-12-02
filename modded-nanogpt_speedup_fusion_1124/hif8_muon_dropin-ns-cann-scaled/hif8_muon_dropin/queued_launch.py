"""Add opt-in TorchNPU queue bindings without changing EasyASC kernel math."""


def add_queue_bindings(source, descriptors):
    marker = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"
    if source.count(marker) != 1:
        raise ValueError("unexpected pinned EasyASC binding template")
    definitions, bindings = [], []
    for desc in descriptors:
        name = desc["name"]
        if name not in {"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}:
            raise ValueError("queue bridge is limited to the two Muon producers")
        tensors, scalars = desc["tensor_params"], desc["scalar_params"]
        params = ["at::Tensor " + value for value in tensors] + [ctype + " " + value for value, ctype in scalars]
        args = ["ptr_" + value for value in tensors] + ["workspace"]
        args += [value for value, _ in scalars] + ["blockDim", "stream.stream(false)"]
        queued = name + "_queued"
        definitions.append('''void {queued}({params})
{{
    int devidx = {first}.device().index();
    const c10::OptionalDeviceGuard guard(at::device_of({first}));
    c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream(devidx);
    const c10::Device device = {first}.device();
    {pointers}
    uint32_t coreNum = easyasc_dl_core_num(devidx, {cores}, true);
    uint32_t blockDim = {blocks};
    (void)coreNum;
    void *workspace = easyasc_dl_workspace({first}, (int64_t)({workspace}));
    // Only raw pointers/scalars enter the task. Tensor destruction on a queue
    // worker can recurse into allocator event recording. The Python adapter
    // records storage on this stream on the caller thread before submission.
    // stream(false) is used only inside the native queue, preserving FIFO order.
    auto handler = [=]() -> int {{
        const c10::OptionalDeviceGuard queued_guard(device);
        {launch}({args});
        return 0;
    }};
    at_npu::native::OpCommand cmd;
    cmd.Name("{queued}");
    cmd.SetCustomHandler(handler);
    cmd.Run();
}}
'''.format(queued=queued, params=", ".join(params), first=tensors[0],
           pointers="\n    ".join("void *ptr_{0} = {0}.data_ptr();".format(value) for value in tensors),
           cores=desc["core_num"],
           blocks=desc["block_dim_expr"], workspace=desc["workspace_alloc_expr"],
           launch=desc["launch_symbol"], args=", ".join(args)))
        bindings.append('    m.def("{0}", &{0}, "{0}");'.format(queued))
    include = '#include "torch_npu/csrc/core/npu/NPUStream.h"'
    if source.count(include) != 1:
        raise ValueError("unexpected pinned EasyASC stream include")
    source = source.replace(include, include + '\n#include "torch_npu/csrc/framework/OpCommand.h"')
    return source.replace(marker, "\n".join(definitions) + "\n" + marker + "\n" + "\n".join(bindings))
