#!/usr/bin/env bash
# Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sdk=${SYNAPSE_INCLUDE:-/usr/include/habanalabs}
lib=${SYNAPSE_LIB:-/usr/lib/habanalabs}
cc=( "${PARASCC:-parascc}" -parasdevice gaudi:gaudi2 -std=c++20 "-I$sdk" )
host=( "${CXX:-clang++}" -std=c++20 "-I$sdk" )
case ${1:-mock} in
  mock|sanitize|hardware) ;;
  *) echo "Usage: $0 [mock|sanitize|hardware]" >&2; exit 2 ;;
esac
unset PARAS_SHOW_ALL_DEVICES
if [[ ${1:-} == hardware ]]; then
  export GC_KERNEL_PATH=${GC_KERNEL_PATH:-"$lib/libtpc_kernels.so"}
  "${cc[@]}" smoke.cpp "-L$lib" "-Wl,-rpath,$lib" -lSynapse -o "$work/smoke"
  "$work/smoke"
  exit
fi
unset GAUDI_TEST_MODULE GAUDI_TEST_LEGACY HABANA_VISIBLE_DEVICES HABANA_VISIBLE_MODULES
if [[ -z ${SYNAPSE_INCLUDE:-} && ! -f "$sdk/synapse_api.h" ]]; then
  echo "No installed SDK detected. Using test-only mock declarations."
  cc+=(-DPARAS_TEST_STUBS "-I$PWD/stubs")
  host+=(-DPARAS_TEST_STUBS "-I$PWD/stubs")
fi
if [[ ${1:-} == sanitize ]]; then
  cc+=(-fsanitize=address,undefined -fno-omit-frame-pointer)
  host+=(-fsanitize=address,undefined -fno-omit-frame-pointer)
fi
cat >"$work/hl-smi" <<'EOF'
#!/bin/sh
if [ "${GAUDI_TEST_LEGACY:-}" = 1 ]; then
  [ "$2" = name,module_id ] || { echo "Unsupported field"; exit 1; }
  echo "HL-225, 5"
else
  echo "Intel Gaudi 2, 2, 7, 95000, mock-v1"
  echo "HL-225, 5, 3, 96000, mock-v2"
fi
EOF
chmod +x "$work/hl-smi"
export PATH="$work:$PATH" PARAS_GAUDI_AS_GPU=1
"${host[@]}" -fPIC -c mock.cpp -o "$work/mock.o"
# Separate consumers must use one mock Synapse library and discovery runtime.
links=("-L$work" "-Wl,-rpath,$work")
"${host[@]}" -shared "$work/mock.o" -o "$work/libsynmock.so"
"${cc[@]}" -Werror -shared -fPIC -fvisibility=hidden provider.cpp "${links[@]}" -lsynmock -o "$work/libprovider.so"
"${cc[@]}" regression.cpp "${links[@]}" -lprovider -lsynmock -o "$work/regression"
HABANA_VISIBLE_MODULES=5 "$work/regression" 5
HABANA_VISIBLE_DEVICES=7 "$work/regression" 2
HABANA_VISIBLE_DEVICES=3 HABANA_VISIBLE_MODULES=2 "$work/regression" none
HABANA_VISIBLE_MODULES=2,invalid "$work/regression" none
GAUDI_TEST_LEGACY=1 HABANA_VISIBLE_DEVICES=5 "$work/regression" none
GAUDI_TEST_LEGACY=1 HABANA_VISIBLE_MODULES=5 "$work/regression" legacy
timeout 60 "$work/regression"
PARAS_NO_QUEUE_REWRITE=1 "${cc[@]}" -DPARAS_TEST_MOCK smoke.cpp "$work/mock.o" -o "$work/smoke"
"$work/smoke"
"${cc[@]}" --otf smoke.cpp >"$work/transformed"
grep -q 'paras_gaudi::detail::matmul' "$work/transformed"
grep -q 'paras_gaudi::op::add' "$work/transformed"
if "${cc[@]}" -c fallback.cpp -o "$work/unsupported.o" >"$work/rejection" 2>&1; then
  echo 'An unsupported kernel incorrectly compiled' >&2
  exit 1
fi
grep -q 'Unsupported Gaudi kernel' "$work/rejection"
"${cc[@]}" -DPARAS_GAUDI_HOST_FALLBACK fallback.cpp "$work/mock.o" -o "$work/fallback"
"$work/fallback"
"${cc[@]}" -Werror -fPIC -c types.cpp -o "$work/types.o"
"${cc[@]}" -fPIC -c teardown.cpp -o "$work/teardown.o"
"${cc[@]}" -shared "$work/types.o" "$work/teardown.o" "$work/mock.o" -o "$work/libpool.so"
echo 'extern "C" void exercise_pool(); int main(){exercise_pool();}' >"$work/main.cpp"
"${host[@]}" "$work/main.cpp" "-L$work" "-Wl,-rpath,$work" -lpool -o "$work/exit"
timeout 30 "$work/exit"
echo 'Gaudi mock tests passed'
