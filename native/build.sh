#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
p=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
inc=$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')
c=$ASCEND_HOME_PATH
for g in 1 0 2;do
 name=rsi_gain$g
 bisheng -x asc --npu-arch=dav-3510 -O2 -fPIC -DGAIN=$g -I"$c/asc/include" -I"$c/include" -c scale.asc -o "$name.o"
 g++ -std=c++17 -fvisibility=hidden -fPIC -shared -O1 -DGAIN=$g -DEXTNAME=$name module.cpp "$name.o" \
 -I"$inc" -I"$p/torch/include" -I"$p/torch/include/torch/csrc/api/include" -I"$p/torch_npu/include" -I"$c/include" \
 -L"$p/torch/lib" -L"$p/torch_npu/lib" -L"$c/lib64" -ltorch_python -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendc_runtime -lascendcl -lruntime -lprofapi -lascendalog -lmmpa -lc_sec -Wl,-Bsymbolic -o "$name.so"
 sha256sum "$name.so" > "$name.sha256"
done
