#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
extern "C" void enqueue_gain(void*,void*,uint32_t,void*);
void apply(at::Tensor x,at::Tensor y) {
    TORCH_CHECK(x.device().type()==c10::DeviceType::PrivateUse1 &&
        x.device()==y.device() && x.device().index()==c10_npu::getCurrentNPUStream().device_index(),
        "unexpected device");
    TORCH_CHECK(x.scalar_type()==at::kFloat && y.scalar_type()==at::kFloat &&
        x.is_contiguous() && y.is_contiguous() && x.dim()==2 && x.size(1)==4096 &&
        x.size(0)>0 && x.size(0)<=2048 && x.sizes()==y.sizes() &&
        !x.is_alias_of(y) && !(uintptr_t(x.data_ptr())%32) && !(uintptr_t(y.data_ptr())%32),
        "expected disjoint aligned float32 [1..2048,4096]");
    const auto current = c10_npu::getCurrentNPUStream();
    for (const auto& t : {x, y}) {
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), current);
    }
    void* xp = x.data_ptr();
    void* yp = y.data_ptr();
    const auto size = static_cast<uint32_t>(x.numel());
    auto stream = current.stream();
    at_npu::native::OpCommand op;
    op.Name("RsiGain");
    op.SetCustomHandler([xp, yp, size, stream]() {
        enqueue_gain(xp, yp, size, stream);
        return 0;
    });
    op.Run();
}
PYBIND11_MODULE(EXTNAME, m) {
    m.def("apply_into", &apply, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.attr("abi") = 1;
    m.attr("gain") = GAIN;
}
