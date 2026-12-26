#!/bin/bash
# Offline build. Print <ABI> <SHA256> for the same content-addressed catalog as build_live.sh.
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
for tile in 256 512; do
    name=hc$tile
    flags=(-DRSI_HC_TILE="$tile" -fPIC -O2)
    bisheng -x asc --npu-arch="$arch" "${flags[@]}" -I"$c/asc/include" -I"$c/include" \
        -c "$here/hc_kernel.asc" -o "$name.o"
    g++ -std=c++17 "${flags[@]}" -fvisibility=hidden -shared "$here/hc_module.cpp" "$name.o" \
        -I"$inc" -I"$p/torch/include" -I"$p/torch/include/torch/csrc/api/include" \
        -I"$p/torch_npu/include" -I"$c/include" -L"$p/torch/lib" -L"$p/torch_npu/lib" -L"$c/lib64" \
        -ltorch_python -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendc_runtime -lascendcl -lruntime \
        -lprofapi -lascendalog -lmmpa -lc_sec -Wl,-Bsymbolic -o "$name.tmp.so"
    digest=$(sha256sum "$name.tmp.so" | cut -d' ' -f1)
    mv "$name.tmp.so" "$digest.so"
    printf '%s %s\n' "$name" "$digest"
done
