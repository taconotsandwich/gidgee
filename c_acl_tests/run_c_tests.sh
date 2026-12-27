#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WS_ROOT}"
TARGET_TRIPLE="${CARGO_BUILD_TARGET:-}"
TARGET_TAG="${TARGET_TRIPLE:-host}"
BUILD_DIR="${TMPDIR:-/tmp}/gidgee_c_acl_build_${TARGET_TAG}"
mkdir -p "${BUILD_DIR}"

CC_BIN="${CC:-gcc}"
CXX_BIN="${CXX:-g++}"
RUNNER_CMD="${TARGET_RUNNER:-}"

echo "[1/3] Building Rust C11 staticlib (crates/gidgee-ffi, target=${TARGET_TAG})..."
if [[ -n "${TARGET_TRIPLE}" ]]; then
    cargo build --release -p gidgee-ffi --target "${TARGET_TRIPLE}" --manifest-path "${WS_ROOT}/Cargo.toml"
    STATIC_LIB="${CARGO_TARGET_DIR:-${WS_ROOT}/target}/${TARGET_TRIPLE}/release/libgidgee_ffi.a"
else
    cargo build --release -p gidgee-ffi --manifest-path "${WS_ROOT}/Cargo.toml"
    STATIC_LIB="${CARGO_TARGET_DIR:-${WS_ROOT}/target}/release/libgidgee_ffi.a"
fi
FFI_INC="${WS_ROOT}/crates/gidgee-ffi/include"
ACL_INC="${ACL_INCLUDE_DIR:-${WS_ROOT}/cpp_acl_oracle/includes}"
RTM_INC="${RTM_INCLUDE_DIR:-${WS_ROOT}/../mulga/cpp_rtm_oracle/includes}"

case "${TARGET_TRIPLE:-$(uname -s)}" in
    *android*) LINK_LIBS=(-lm -ldl) ;;
    *apple-darwin*|*apple-ios*|Darwin*) LINK_LIBS=(-lpthread -lm) ;;
    *windows-gnu*|MINGW*|MSYS*|CYGWIN*) LINK_LIBS=(-lpthread -lm -lws2_32 -luserenv -lntdll -lbcrypt -lsynchronization) ;;
    *) LINK_LIBS=(-lpthread -lm -ldl) ;;
esac

echo "[2/3] Compiling & running pure C11 ABI test (${CC_BIN} -std=c11)..."
${CC_BIN} -std=c11 -O2 -Wall -Wextra -Werror ${EXTRA_CFLAGS:-} \
    -I"${FFI_INC}" \
    "${SCRIPT_DIR}/test_pure_c_abi.c" \
    "${STATIC_LIB}" "${LINK_LIBS[@]}" \
    -o "${BUILD_DIR}/test_pure_c_abi"
if [[ "${COMPILE_ONLY:-0}" != "1" ]]; then ${RUNNER_CMD} "${BUILD_DIR}/test_pure_c_abi"; fi

echo "[3/3] Compiling & running bidirectional C++17 upstream ACL v2.2.0 <-> gidgee parity suite..."
${CXX_BIN} -std=c++17 -O2 -ffp-contract=off -Wno-deprecated-declarations ${EXTRA_CXXFLAGS:-} \
    -DRTM_NO_INTRINSICS \
    -I"${FFI_INC}" \
    -I"${ACL_INC}" \
    -I"${RTM_INC}" \
    "${SCRIPT_DIR}/test_upstream_acl_parity.cpp" \
    "${STATIC_LIB}" "${LINK_LIBS[@]}" \
    -o "${BUILD_DIR}/test_upstream_acl_parity"
if [[ "${COMPILE_ONLY:-0}" != "1" ]]; then ${RUNNER_CMD} "${BUILD_DIR}/test_upstream_acl_parity"; fi
