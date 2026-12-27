#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

extern "C" void run_tensor_op(void *, void *, void *, uint32_t, void *);

static void apply(at::Tensor x, at::Tensor rhs, at::Tensor out) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                x.device().index() == c10_npu::getCurrentNPUStream().device_index(),
                "Expected current NPU");
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 3 && x.numel() > 0 && x.numel() <= (1 << 26) &&
                x.numel() % RSI_TILE == 0, "Unsupported size");
    for (const auto& t : {x, rhs, out}) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kFloat &&
                    t.sizes() == x.sizes() && t.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0,
                    "Expected aligned contiguous FP32 tensors with identical metadata");
    }
    TORCH_CHECK(!x.is_alias_of(out) && !rhs.is_alias_of(out), "Output overlaps input");
    // Keep Tensor destruction off the task queue thread.
    const auto current = c10_npu::getCurrentNPUStream();
    for (const auto& t : {x, rhs, out}) {
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), current);
    }
    void* xp = x.data_ptr();
    void* rp = rhs.data_ptr();
    void* yp = out.data_ptr();
    const auto size = static_cast<uint32_t>(x.numel());
    auto stream = current.stream();
    at_npu::native::OpCommand op;
    op.Name("RsiLiveTensor");
    op.SetCustomHandler([xp, rp, yp, size, stream]() {
        run_tensor_op(xp, rp, yp, size, stream);
        return 0;
    });
    op.Run();
}

PYBIND11_MODULE(rsi_tensor, m) {
    m.attr("abi") = 2;
    m.attr("kind") = RSI_OP;
    m.attr("tile") = RSI_TILE;
    m.def("apply_into", &apply, pybind11::call_guard<pybind11::gil_scoped_release>());
}
