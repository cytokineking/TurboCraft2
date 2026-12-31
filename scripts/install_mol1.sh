#!/usr/bin/env bash
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).
# Build the standalone native `cf-af3` binary (NVIDIA CUDA / Apple Silicon Metal) or
# Cloud TPU JAX + Pallas Mosaic wrapper (with `colabfold-cpp` CPU `af3-featurise`).
# Invoked by default from `install.sh` (opt out with `install.sh --no-mol1`).
#
# Licensing note:
#   - colabfold-cuda / colabfold-metal / colabfold-cpp (Sergey Ovchinnikov) is open source under the Beerware license.
#   - Mol-1 (Molence Bio, https://github.com/molence/Mol-1) is open source under Apache-2.0;
#     quantized weights are fetched separately via https://huggingface.co/sokrypton/af3-any-model.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${REPO_ROOT}/.bindcraft-tools"

# Tested upstream revisions (override with --ref=<git-ref> if upgrading intentionally).
PINNED_CUDA_REF="0fa78b371649009d936b82e335a1b4e182602254"
PINNED_METAL_REF="f44d58d127ff5003c3dadc706557e71746b5b34e"
PINNED_CPP_REF="5a877db0958acea2c772b3fdf732509ae58a88b1"

FETCH_WEIGHTS=1
WEIGHTS_DIR="${LOCALFOLD_WEIGHTS_DIR:-}"
CUSTOM_REF=""
CUDA_ARCHS=""
FORCE_TPU=0
TPU_PYTHON=""

for arg in "$@"; do
  case "$arg" in
    --fetch-weights) FETCH_WEIGHTS=1 ;;
    --no-fetch-weights) FETCH_WEIGHTS=0 ;;
    --tpu) FORCE_TPU=1 ;;
    --python=*) TPU_PYTHON="${arg#*=}" ;;
    --weights-dir=*) WEIGHTS_DIR="${arg#*=}" ;;
    --ref=*) CUSTOM_REF="${arg#*=}" ;;
    --archs=*) CUDA_ARCHS="${arg#*=}"; CUDA_ARCHS="${CUDA_ARCHS//,/ }" ;;
    -h|--help)
      cat <<EOF
usage: bash scripts/install_mol1.sh [--tpu] [--python=PATH] [--no-fetch-weights] [--weights-dir=DIR] [--ref=GIT_REF] [--archs="80 89 90 120"]

Installs \`.bindcraft-tools/cf-af3\` from tested pinned upstream revisions and pre-fetches the
Mol-1 int8 weights (~503 MB) by default:
  - Google Cloud TPU: sokrypton/colabfold-cpp @ ${PINNED_CPP_REF:0:12} (CPU \`af3-featurise\`) + vendored \`bindcraft._mol1_tpu\` wrapper
  - Linux / NVIDIA CUDA: sokrypton/colabfold-cuda @ ${PINNED_CUDA_REF:0:12} (\`bash build.sh af3\`)
  - macOS / Apple Silicon: sokrypton/colabfold-metal @ ${PINNED_METAL_REF:0:12} (\`bash build.sh featurise af3\`)

Options:
  --tpu                 Force Cloud TPU backend (auto-detected on TPU VMs via /dev/accel0, TPU env, or VFIO 0x1ae0)
  --python=PATH         Python interpreter for the TPU cf-af3 wrapper (default: active venv, .venv, or python3)
  --fetch-weights       Download Mol-1 int8 weights right after building (default)
  --no-fetch-weights    Skip weight download (note: first Mol-1 fold will require network access)
  --weights-dir=DIR     Override weights directory (default: ~/.cache/localfold)
  --ref=GIT_REF         Override pinned upstream commit/branch/tag
  --archs="80 89 90"    Linux CUDA SM arch list (required on GPU-less HPC login/build nodes)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

detect_tpu_host() {
  if [[ -e /dev/accel0 || -n "${TPU_ACCELERATOR_TYPE:-}" || -n "${TPU_VISIBLE_CHIPS:-}" ]]; then
    return 0
  fi
  local _vfile=""
  for _vfile in /sys/class/vfio-dev/vfio*/device/vendor; do
    [[ -r "${_vfile}" ]] || continue
    if [[ "$(<"${_vfile}")" == "0x1ae0" ]]; then
      return 0
    fi
  done
  return 1
}

verify_cf_af3() {
  local out=""
  out="$(env -u LD_LIBRARY_PATH "$1" --help 2>&1 || true)"
  grep -q -- '--model' <<< "${out}"
}

mkdir -p "${TOOLS_DIR}"
OS="$(uname -s)"
ARCH="$(uname -m)"
CUDA_LIB_DIR=""
STAGE_DIR=""
trap '[[ -n "${STAGE_DIR:-}" ]] && rm -rf "${STAGE_DIR}"' EXIT

if ! command -v git >/dev/null 2>&1; then
  echo "Prerequisite missing: git is required to install cf-af3." >&2
  exit 1
fi

IS_TPU=0
if [[ "${FORCE_TPU}" -eq 1 ]] || { [[ "${OS}" == "Linux" ]] && detect_tpu_host; }; then
  IS_TPU=1
  SRC_REPO="https://github.com/sokrypton/colabfold-cpp.git"
  SRC_DIR="${TOOLS_DIR}/colabfold-cpp"
  TARGET_REF="${CUSTOM_REF:-${PINNED_CPP_REF}}"
  if ! command -v g++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; then
    echo "Prerequisite missing: g++ (C++ compiler) is required to compile af3-featurise on TPU." >&2
    exit 1
  fi
  if [[ -z "${TPU_PYTHON}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
      TPU_PYTHON="${VIRTUAL_ENV}/bin/python"
    elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
      TPU_PYTHON="${REPO_ROOT}/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
      TPU_PYTHON="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
      TPU_PYTHON="$(command -v python)"
    else
      echo "Prerequisite missing: Python interpreter not found; pass --python=/path/to/python." >&2
      exit 1
    fi
  fi
  echo "Using Cloud TPU Mol-1 JAX + Pallas Mosaic backend (python=${TPU_PYTHON})"
elif [[ "${OS}" == "Darwin" && "${ARCH}" == "arm64" ]]; then
  SRC_REPO="https://github.com/sokrypton/colabfold-metal.git"
  SRC_DIR="${TOOLS_DIR}/colabfold-metal"
  TARGET_REF="${CUSTOM_REF:-${PINNED_METAL_REF}}"
  BUILD_ARGS=(featurise af3)
  SDK_PATH=""
  if ! xcrun --find clang++ >/dev/null 2>&1 || ! SDK_PATH="$(xcrun --show-sdk-path 2>/dev/null)" || [[ ! -d "${SDK_PATH}" ]]; then
    echo "Prerequisite missing: Xcode Command Line Tools / macOS SDK (run 'xcode-select --install')." >&2
    exit 1
  fi
  echo "Using macOS Apple Silicon Metal SDK: ${SDK_PATH}"
elif [[ "${OS}" == "Linux" ]]; then
  SRC_REPO="https://github.com/sokrypton/colabfold-cuda.git"
  SRC_DIR="${TOOLS_DIR}/colabfold-cuda"
  TARGET_REF="${CUSTOM_REF:-${PINNED_CUDA_REF}}"
  BUILD_ARGS=(af3)
  if ! command -v g++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; then
    echo "Prerequisite missing: g++ (C++ compiler) is required on Linux." >&2
    exit 1
  fi
  # Prefer a complete CUDA toolkit (carrying unversioned libcublas.so + headers),
  # then accept versioned CUDA 13/12 pip wheels (e.g. jax[cuda13] nvidia/cu13) via
  # temporary linker-only libcublas.so / libcublasLt.so shims (matching install_cf_af2.sh).
  _chosen_nvcc=""
  _nvcc_root=""
  _cublas_suffix=""
  _nvcc_candidates=()
  [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]] && _nvcc_candidates+=("${CUDA_HOME}/bin/nvcc")
  for _cu_bin in /usr/local/cuda/bin /usr/local/cuda-13*/bin /usr/local/cuda-12*/bin; do
    [[ -x "${_cu_bin}/nvcc" ]] && _nvcc_candidates+=("${_cu_bin}/nvcc")
  done
  if command -v nvcc >/dev/null 2>&1; then
    _nvcc_candidates+=("$(command -v nvcc)")
  fi
  for _py in "${BINDCRAFT_PYTHON:-}" "${TPU_PYTHON:-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "${REPO_ROOT}/.venv/bin/python" "$(command -v python3 || true)"; do
    [[ -n "${_py}" && -x "${_py}" ]] || continue
    while IFS= read -r _py_nvcc; do
      [[ -n "${_py_nvcc}" ]] && _nvcc_candidates+=("${_py_nvcc}")
    done < <("${_py}" -c 'import pathlib
try:
    import nvidia
except Exception:
    raise SystemExit(0)
for r in getattr(nvidia, "__path__", ()):
    for p in sorted(pathlib.Path(r).glob("*/bin/nvcc")):
        if p.is_file():
            print(p)
' 2>/dev/null || true)
  done
  for _suffix in "" .13 .12; do
    for _cand in ${_nvcc_candidates[@]+"${_nvcc_candidates[@]}"}; do
      [[ -x "${_cand}" ]] || continue
      _real="$(readlink -f "${_cand}" 2>/dev/null || echo "${_cand}")"
      _root="$(cd "$(dirname "${_real}")/.." && pwd)"
      if [[ ! -f "${_root}/include/cublas_v2.h" && ! -f "${_root}/targets/x86_64-linux/include/cublas_v2.h" && ! -f "${_root}/targets/sbsa-linux/include/cublas_v2.h" ]]; then
        continue
      fi
      for _dir in "${_root}/lib64" "${_root}/lib" "${_root}/targets/x86_64-linux/lib" "${_root}/targets/sbsa-linux/lib"; do
        if [[ -e "${_dir}/libcublas.so${_suffix}" && -e "${_dir}/libcublasLt.so${_suffix}" ]]; then
          _chosen_nvcc="${_cand}"
          _nvcc_root="${_root}"
          CUDA_LIB_DIR="${_dir}"
          _cublas_suffix="${_suffix}"
          break 3
        fi
      done
    done
  done
  if [[ -z "${_chosen_nvcc}" ]]; then
    echo "Prerequisite missing: no CUDA toolkit containing nvcc, cublas_v2.h, libcublas, and libcublasLt was found (checked CUDA_HOME, /usr/local/cuda*, PATH, and jax[cuda13] pip wheels)." >&2
    exit 1
  fi
  if [[ -z "${CUDA_ARCHS}" ]]; then
    _gpu_caps=""
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! _gpu_caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)" || [[ -z "${_gpu_caps//[[:space:]]/}" ]]; then
      echo "No NVIDIA GPU detected via nvidia-smi and --archs was not specified." >&2
      echo 'On a GPU-less login/build node, pass SM architectures explicitly, e.g.: bash scripts/install_mol1.sh --archs="80 89 90 120"' >&2
      exit 1
    fi
  fi
  export PATH="$(dirname "${_chosen_nvcc}"):${PATH}"
  export CUDA_HOME="${_nvcc_root}"
  echo "Using CUDA toolkit: ${_chosen_nvcc} (CUDA_HOME=${CUDA_HOME})"
  BUILD_ARGS+=("--cuda-home=${_nvcc_root}")
  for _lib_dir in "${_nvcc_root}/lib64" "${_nvcc_root}/lib" "${_nvcc_root}/targets/x86_64-linux/lib" "${_nvcc_root}/targets/sbsa-linux/lib"; do
    if [[ -d "${_lib_dir}" ]]; then
      export LIBRARY_PATH="${_lib_dir}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
      export LD_LIBRARY_PATH="${_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  done
  if [[ -n "${_cublas_suffix}" ]]; then
    # Keep linker-only shims out of the toolkit and the parent JAX process.
    STAGE_DIR="$(mktemp -d "${TOOLS_DIR}/.cf-af3.XXXXXXXX")"
    for _lib in libcublas libcublasLt; do
      ln -s "${CUDA_LIB_DIR}/${_lib}.so${_cublas_suffix}" "${STAGE_DIR}/${_lib}.so"
    done
    export LIBRARY_PATH="${STAGE_DIR}:${LIBRARY_PATH}"
  fi
  if [[ -n "${CUDA_LIB_DIR}" ]]; then
    BUILD_ARGS+=("--rpath=${CUDA_LIB_DIR}")
  fi
  if [[ -n "${CUDA_ARCHS}" ]]; then
    BUILD_ARGS+=("--archs=${CUDA_ARCHS}")
  fi
  if [[ ! -f "${_nvcc_root}/include/cupti.h" && -f "${_nvcc_root}/extras/CUPTI/include/cupti.h" ]]; then
    export CPATH="${_nvcc_root}/extras/CUPTI/include${CPATH:+:${CPATH}}"
    export LIBRARY_PATH="${_nvcc_root}/extras/CUPTI/lib64${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  fi
else
  echo "Unsupported platform ${OS}/${ARCH}. Build cf-af3 manually from colabfold-cuda or colabfold-metal and set CF_AF3_BIN." >&2
  exit 1
fi

if [[ -d "${SRC_DIR}/.git" ]]; then
  echo "Updating checkout in ${SRC_DIR} -> ${TARGET_REF}..."
  git -C "${SRC_DIR}" fetch --tags origin
else
  echo "Cloning ${SRC_REPO} into ${SRC_DIR}..."
  git clone "${SRC_REPO}" "${SRC_DIR}"
fi

if ! git -C "${SRC_DIR}" checkout --detach "${TARGET_REF}" >/dev/null 2>&1; then
  git -C "${SRC_DIR}" fetch origin "${TARGET_REF}"
  git -C "${SRC_DIR}" checkout --detach FETCH_HEAD
fi
git -C "${SRC_DIR}" submodule update --init --recursive
RESOLVED_SHA="$(git -C "${SRC_DIR}" rev-parse --short HEAD)"
echo "Checked out ${SRC_DIR} at ${RESOLVED_SHA}"

if [[ "${IS_TPU}" -eq 1 ]]; then
  echo "Building CPU featurise tool (af3-featurise, fetch-weights)..."
  CXX_BIN="$(command -v g++ || command -v c++)"
  (
    cd "${SRC_DIR}/featurise"
    "${CXX_BIN}" -std=c++17 -O2 -ffp-contract=off -pthread featurise.cpp -ldl -o featurise.building
    mv -f featurise.building featurise
    for _tool in af3-featurise fetch-weights resolve-templates msa-search; do
      ln -sfn featurise "$_tool"
    done
  )
  if [[ "${FETCH_WEIGHTS}" -eq 1 ]]; then
    FETCHER="${SRC_DIR}/featurise/fetch-weights"
    if [[ ! -x "${FETCHER}" ]]; then
      echo "Error: expected weight fetcher at ${FETCHER} was not built; pass --no-fetch-weights to skip." >&2
      exit 1
    fi
    if [[ -n "${WEIGHTS_DIR}" ]]; then
      mkdir -p "${WEIGHTS_DIR}"
      "${FETCHER}" mol1 --weights-dir="${WEIGHTS_DIR}"
    else
      "${FETCHER}" mol1
    fi
  fi
  DEST_BIN="${TOOLS_DIR}/cf-af3"
  TMP_WRAPPER="${DEST_BIN}.tmp.$$"
  {
    printf '#!/usr/bin/env bash\n# turbocraft2-cf-af3-wrapper\n'
    printf 'export TURBOCRAFT2_COLABFOLD_CPP_DIR=%q\n' "${SRC_DIR}"
    printf 'export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/turbocraft2/mol1_tpu_xla}"\n'
    printf 'mkdir -p "${JAX_COMPILATION_CACHE_DIR}" 2>/dev/null || true\n'
    printf 'export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"\n' "${REPO_ROOT}"
    printf 'exec %q -m bindcraft._mol1_tpu.cli "$@"\n' "${TPU_PYTHON}"
  } > "${TMP_WRAPPER}"
  chmod +x "${TMP_WRAPPER}"
  mv -f "${TMP_WRAPPER}" "${DEST_BIN}"
  INSTALL_KIND="tpu-wrapper"
else
  echo "Building cf-af3 (${BUILD_ARGS[*]})..."
  if ! (cd "${SRC_DIR}" && bash build.sh "${BUILD_ARGS[@]}"); then
    if [[ -f /tmp/localfold-cuda-build.log ]]; then
      echo "--- /tmp/localfold-cuda-build.log (errors) ---" >&2
      grep -nE "error:|fatal error:|undefined reference|cannot find|No such file" /tmp/localfold-cuda-build.log | awk 'NR<=60' >&2 || tail -n 60 /tmp/localfold-cuda-build.log >&2
    fi
    exit 1
  fi

  if [[ ! -x "${SRC_DIR}/cf-af3" ]]; then
    echo "Error: build finished, but ${SRC_DIR}/cf-af3 is missing or not executable." >&2
    exit 1
  fi

  if [[ "${FETCH_WEIGHTS}" -eq 1 ]]; then
    FETCHER="${SRC_DIR}/cpp/featurise/fetch-weights"
    if [[ ! -x "${FETCHER}" ]]; then
      echo "Error: expected weight fetcher at ${FETCHER} was not built; pass --no-fetch-weights to skip." >&2
      exit 1
    fi
    if [[ -n "${WEIGHTS_DIR}" ]]; then
      mkdir -p "${WEIGHTS_DIR}"
      "${FETCHER}" mol1 --weights-dir="${WEIGHTS_DIR}"
    else
      "${FETCHER}" mol1
    fi
  fi

  # Verify runtime execution without inherited LD_LIBRARY_PATH before publishing `.bindcraft-tools/cf-af3`.
  DEST_BIN="${TOOLS_DIR}/cf-af3"
  INSTALL_KIND="symlink"
  if verify_cf_af3 "${SRC_DIR}/cf-af3"; then
    rm -f "${DEST_BIN}"
    ln -sfn "${SRC_DIR}/cf-af3" "${DEST_BIN}"
  elif [[ "${OS}" == "Linux" && -n "${CUDA_LIB_DIR}" ]]; then
    TMP_WRAPPER="${DEST_BIN}.tmp.$$"
    {
      printf '#!/usr/bin/env bash\n# turbocraft2-cf-af3-wrapper\n'
      printf 'LD_LIBRARY_PATH=%q"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec %q "$@"\n' "${CUDA_LIB_DIR}" "${SRC_DIR}/cf-af3"
    } > "${TMP_WRAPPER}"
    chmod +x "${TMP_WRAPPER}"
    mv -f "${TMP_WRAPPER}" "${DEST_BIN}"
    INSTALL_KIND="wrapper"
  else
    env -u LD_LIBRARY_PATH "${SRC_DIR}/cf-af3" --help >&2 || true
    echo "Error: built cf-af3 failed isolated check ('env -u LD_LIBRARY_PATH cf-af3 --help')." >&2
    exit 1
  fi
fi

if ! verify_cf_af3 "${DEST_BIN}"; then
  env -u LD_LIBRARY_PATH "${DEST_BIN}" --help >&2 || true
  echo "Error: installed ${DEST_BIN} failed isolated check (missing '--model' without LD_LIBRARY_PATH)." >&2
  exit 1
fi

echo "Installed cf-af3 (${RESOLVED_SHA}, ${INSTALL_KIND}) -> ${DEST_BIN}"
echo "Done. TurboCraft2 will auto-detect ${DEST_BIN} when you run \`turbocraft2 design ... --mol1\` or \`turbocraft2 mol1-rank <dir>\`."
