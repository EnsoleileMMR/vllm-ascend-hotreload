#!/bin/bash
# Build a device-local, content-addressed catalog. Never load a .so path from HTTP.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:?private output directory}
mkdir -p "$dir"
cd "$dir"
p=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
inc=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
c=${ASCEND_HOME_PATH:?CANN not set}
arch=${RSI_NPU_ARCH:-dav-3510}
for spec in copy:1:1024 copy_small:1:256 add:2:512; do
    IFS=: read -r name op tile <<< "$spec"
    flags=(-DRSI_TILE="$tile" -DRSI_OP="$op" -fPIC -O2)
    bisheng -x asc --npu-arch="$arch" "${flags[@]}" -I"$c/asc/include" -I"$c/include" \
        -c "$here/live_kernel.asc" -o "$name.o"
    g++ -std=c++17 "${flags[@]}" -fvisibility=hidden -shared "$here/live_module.cpp" "$name.o" \
        -I"$inc" -I"$p/torch/include" -I"$p/torch/include/torch/csrc/api/include" \
        -I"$p/torch_npu/include" -I"$c/include" -L"$p/torch/lib" -L"$p/torch_npu/lib" -L"$c/lib64" \
        -ltorch_python -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendc_runtime -lascendcl -lruntime \
        -lprofapi -lascendalog -lmmpa -lc_sec -Wl,-Bsymbolic -o "$name.tmp.so"
    digest=$(sha256sum "$name.tmp.so" | cut -d' ' -f1)
    mv "$name.tmp.so" "$digest.so"
    printf '%s %s\n' "$name" "$digest"
done
