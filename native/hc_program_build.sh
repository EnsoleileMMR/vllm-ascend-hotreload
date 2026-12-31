#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build one stable OpCommand extension and one or more independent CANN programs.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:?private catalog directory}
if (( $# == 2 )) && [[ -d "$2" && -d "$1/csrc" ]]; then
    here=$(cd "$1/csrc" && pwd)
    dir="$2"
    tiles=(256)
    if [[ -f "$here/hc_tile.h" ]]; then
        tile=$(cat "$here/hc_tile.h")
        [[ "$tile" =~ ^#define[[:blank:]]+RSI_HC_TILE[[:blank:]]+([1-9][0-9]{1,3})$ ]] || exit 2
        tiles=("${BASH_REMATCH[1]}")
    fi
else
    shift
    tiles=("${@:-256}")
fi
mkdir -p "$dir"
cd "$dir"
stage=$(mktemp -d .hc.XXXXXX)
trap 'rm -rf -- "$stage"' EXIT
python_bin="${HR_NATIVE_PYTHON:-python}"
torch=$("$python_bin" -c 'import importlib.util; print(next(iter(importlib.util.find_spec("torch").submodule_search_locations)))')
npu=$("$python_bin" -c 'import importlib.util; print(next(iter(importlib.util.find_spec("torch_npu").submodule_search_locations)))')
inc=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("include"))')
c=${ASCEND_HOME_PATH:?CANN not set}
arch=${RSI_NPU_ARCH:-dav-3510}
flags=(-fPIC -O2 -DRSI_HC_PROGRAM=1)
# TORCH_CHECK records __FILE__. Keep isolated job paths out of the Host digest.
cpp=(-std=c++17 "${flags[@]}" -ffile-prefix-map="$here"=csrc -fvisibility=hidden
     -I"$inc" -I"$torch/include" -I"$torch/include/torch/csrc/api/include"
     -I"$npu/include" -I"$c/include")
cache=${HR_NATIVE_INTERMEDIATES:-}
host="$stage/rsi_hc.so"
if [[ -n "$cache" ]]; then
    # The parent serializes builds. Hash the actual preprocessed C++ (including
    # torch / torch_npu / CANN headers) within this session and pinned recipe.
    key=$( { g++ -dumpfullversion; g++ -dumpmachine; g++ "${cpp[@]}" -E -P "$here/hc_module.cpp"; } \
        | sha256sum | cut -d' ' -f1)
    if [[ -f "$cache/$key.sha" && -f "$cache/$key.so" ]]; then
        cp "$cache/$key.so" "$host"
        [[ $(sha256sum "$host" | cut -d' ' -f1) == "$(cat "$cache/$key.sha")" ]] || exit 1
    fi
fi
if [[ ! -f "$host" ]]; then
    g++ "${cpp[@]}" -shared "$here/hc_module.cpp" -L"$torch/lib" -L"$npu/lib" -L"$c/lib64" \
        -ltorch_python -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendcl -Wl,-Bsymbolic -o "$host"
    if [[ -n "$cache" ]]; then
        cp "$host" "$cache/$key.so"
        sha256sum "$host" | cut -d' ' -f1 >"$stage/checksum"
        mv "$stage/checksum" "$cache/$key.sha"
    fi
fi
for tile in "${tiles[@]}"; do
    [[ $tile =~ ^[1-9][0-9]{1,3}$ ]] && (( tile <= 2048 && tile % 32 == 0 )) || exit 2
    bisheng -x asc --npu-arch="$arch" "${flags[@]}" -DRSI_HC_TILE="$tile" \
        -I"$c/asc/include" -I"$c/include" -c "$here/hc_kernel.asc" -o "$stage/k.o"
    objcopy --dump-section .aicore_binary="$stage/k.bin" "$stage/k.o" /dev/null
    "$python_bin" - "$stage" "$tile" <<'PY'
from pathlib import Path
import json, os, runpy, sys
if os.environ.get("HR_NATIVE_PACKER"):
    pack = runpy.run_path(os.environ["HR_NATIVE_PACKER"])["pack"]
else:
    from vllm_ascend_hotreload.live.bundle import pack

stage, tile = Path(sys.argv[1]), int(sys.argv[2])
row, payload = pack((stage/"rsi_hc.so").read_bytes(), (stage/"k.bin").read_bytes(),
                    symbol="hc_combine", blocks=32, module="rsi_hc", entry="apply_into",
                    abi=1, kind="hc_combine_final", tile=tile)
key = row["sha256"]
for name, content in ((key+".hrp", payload), (key+".json", json.dumps(row, sort_keys=True).encode())):
    (stage/name).write_bytes(content)
    (stage/name).replace(name)
print("hc" + str(tile), key, flush=True)
PY
done
