// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

extern "C" void run_hc_combine(void *, void *, void *, void *, uint32_t, uint32_t, uint32_t, void *);

static void apply(at::Tensor x, at::Tensor block, at::Tensor weights, at::Tensor out) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                x.device().index() == c10_npu::getCurrentNPUStream().device_index(),
                "Expected the current NPU");
    TORCH_CHECK(x.dim() == 3 && x.numel() > 0 && x.numel() <= (1 << 26) && x.size(2) % 8 == 0,
                "Expected [rows, channels, aligned_width] within the HC limit");
    TORCH_CHECK(block.dim() == 2 && block.size(0) == x.size(0) && block.size(1) == x.size(2) &&
                weights.dim() == 2 && weights.size(0) == x.size(0) && weights.size(1) == x.size(1) &&
                out.sizes() == x.sizes(), "Invalid HC block, weight or output geometry");
    for (const auto& arg : {x, block, weights, out}) {
        TORCH_CHECK(arg.device() == x.device() && arg.scalar_type() == at::kFloat &&
                    arg.is_contiguous() && reinterpret_cast<uintptr_t>(arg.data_ptr()) % 32 == 0,
                    "HC tensors must be aligned contiguous FP32 on the same NPU");
    }
    auto dst = reinterpret_cast<uintptr_t>(out.data_ptr());
    for (const auto& input : {x, block, weights}) {
        auto src = reinterpret_cast<uintptr_t>(input.data_ptr());
        TORCH_CHECK(!input.is_alias_of(out) &&
                    (src + input.nbytes() <= dst || dst + out.nbytes() <= src),
                    "HC output overlaps input");
    }
    const auto rows = static_cast<uint32_t>(x.size(0));
    const auto channels = static_cast<uint32_t>(x.size(1));
    const auto width = static_cast<uint32_t>(x.size(2));
    // The device queue may destroy the closure on a different thread.
    // Keep Tensor/Python destruction and data_ptr() on the submitting thread.
    const auto current = c10_npu::getCurrentNPUStream();
    for (const auto& t : {x, block, weights, out}) {
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), current);
    }
    void* xp = x.data_ptr();
    void* bp = block.data_ptr();
    void* wp = weights.data_ptr();
    void* yp = out.data_ptr();
    auto stream = current.stream();
    at_npu::native::OpCommand op;
    op.Name("RsiHcCombine");
    op.SetCustomHandler([xp, bp, wp, yp, rows, channels, width, stream]() {
        run_hc_combine(xp, bp, wp, yp, rows, channels, width, stream);
        return 0;
    });
    op.Run();
}

PYBIND11_MODULE(rsi_hc, m) {
    m.attr("abi") = 1;
    m.attr("kind") = "hc_combine_final";
    m.attr("tile") = RSI_HC_TILE;
    m.def("apply_into", &apply, pybind11::call_guard<pybind11::gil_scoped_release>());
}
