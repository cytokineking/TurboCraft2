#!/usr/bin/env bash
# Build the standalone native `cf-af3` binary for Mol-1 validation from
# sokrypton/colabfold-cuda (Linux/NVIDIA) or sokrypton/colabfold-metal (macOS Apple Silicon).
# Invoked by default from `install.sh` (opt out with `install.sh --no-mol1`).
#
# Licensing note:
#   - colabfold-cuda / colabfold-metal (Sergey Ovchinnikov) is open source under the Beerware license.
#   - Mol-1 (Molence Bio, https://github.com/molence/Mol-1) is open source under Apache-2.0;
#     quantized weights are fetched separately via https://huggingface.co/sokrypton/af3-any-model.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${REPO_ROOT}/.bindcraft-tools"

# Tested upstream revisions (override with --ref=<git-ref> if upgrading intentionally).
PINNED_CUDA_REF="0fa78b371649009d936b82e335a1b4e182602254"
PINNED_METAL_REF="f44d58d127ff5003c3dadc706557e71746b5b34e"

FETCH_WEIGHTS=1
WEIGHTS_DIR="${LOCALFOLD_WEIGHTS_DIR:-}"
CUSTOM_REF=""
CUDA_ARCHS=""

for arg in "$@"; do
  case "$arg" in
    --fetch-weights) FETCH_WEIGHTS=1 ;;
    --no-fetch-weights) FETCH_WEIGHTS=0 ;;
    --weights-dir=*) WEIGHTS_DIR="${arg#*=}" ;;
    --ref=*) CUSTOM_REF="${arg#*=}" ;;
    --archs=*) CUDA_ARCHS="${arg#*=}"; CUDA_ARCHS="${CUDA_ARCHS//,/ }" ;;
    -h|--help)
      cat <<EOF
usage: bash scripts/install_mol1.sh [--no-fetch-weights] [--weights-dir=DIR] [--ref=GIT_REF] [--archs="80 89 90 120"]

Builds the standalone native \`cf-af3\` executable into \`.bindcraft-tools/cf-af3\` from tested
pinned upstream revisions and pre-fetches the Mol-1 int8 weights (~503 MB) by default:
  - Linux / NVIDIA CUDA: sokrypton/colabfold-cuda @ ${PINNED_CUDA_REF:0:12} (\`bash build.sh af3\`)
  - macOS / Apple Silicon: sokrypton/colabfold-metal @ ${PINNED_METAL_REF:0:12} (\`bash build.sh featurise af3\`)

Options:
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

verify_cf_af3() {
  local out=""
  out="$(env -u LD_LIBRARY_PATH "$1" --help 2>&1 || true)"
  grep -q -- '--model' <<< "${out}"
}

mkdir -p "${TOOLS_DIR}"
OS="$(uname -s)"
ARCH="$(uname -m)"
CUDA_LIB_DIR=""

if ! command -v git >/dev/null 2>&1; then
  echo "Prerequisite missing: git is required to install cf-af3." >&2
  exit 1
fi

if [[ "${OS}" == "Darwin" && "${ARCH}" == "arm64" ]]; then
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
  # Prefer a complete CUDA toolkit (carrying libcublas.so) over a pip wheel's compiler-only
  # `.venv/bin/nvcc` (installed by jax[cuda13]), which lacks `-lcublas` / `-lcublasLt` dev symlinks.
  _chosen_nvcc=""
  _nvcc_root=""
  _nvcc_candidates=()
  [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]] && _nvcc_candidates+=("${CUDA_HOME}/bin/nvcc")
  for _cu_bin in /usr/local/cuda/bin /usr/local/cuda-13*/bin /usr/local/cuda-12*/bin; do
    [[ -x "${_cu_bin}/nvcc" ]] && _nvcc_candidates+=("${_cu_bin}/nvcc")
  done
  if command -v nvcc >/dev/null 2>&1; then
    _nvcc_candidates+=("$(command -v nvcc)")
  fi
  for _cand in "${_nvcc_candidates[@]}"; do
    [[ -x "${_cand}" ]] || continue
    _real="$(readlink -f "${_cand}" 2>/dev/null || echo "${_cand}")"
    _root="$(cd "$(dirname "${_real}")/.." && pwd)"
    if [[ -e "${_root}/lib64/libcublas.so" || -e "${_root}/targets/x86_64-linux/lib/libcublas.so" || -e "${_root}/targets/sbsa-linux/lib/libcublas.so" ]]; then
      _chosen_nvcc="${_cand}"
      _nvcc_root="${_root}"
      break
    fi
    if [[ -z "${_chosen_nvcc}" ]]; then
      _chosen_nvcc="${_cand}"
      _nvcc_root="${_root}"
    fi
  done
  if [[ -z "${_chosen_nvcc}" ]]; then
    echo "Prerequisite missing: nvcc (CUDA Toolkit) was not found on PATH or under /usr/local/cuda*." >&2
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
  for _lib_dir in "${_nvcc_root}/lib64" "${_nvcc_root}/targets/x86_64-linux/lib" "${_nvcc_root}/targets/sbsa-linux/lib"; do
    if [[ -d "${_lib_dir}" ]]; then
      if [[ -z "${CUDA_LIB_DIR}" ]] && compgen -G "${_lib_dir}/libcublas.so*" >/dev/null 2>&1; then
        CUDA_LIB_DIR="${_lib_dir}"
      fi
      export LIBRARY_PATH="${_lib_dir}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
      export LD_LIBRARY_PATH="${_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  done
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

if ! verify_cf_af3 "${DEST_BIN}"; then
  env -u LD_LIBRARY_PATH "${DEST_BIN}" --help >&2 || true
  echo "Error: installed ${DEST_BIN} failed isolated check (missing '--model' without LD_LIBRARY_PATH)." >&2
  exit 1
fi

echo "Installed cf-af3 (${RESOLVED_SHA}, ${INSTALL_KIND}) -> ${DEST_BIN}"
echo "Done. TurboCraft2 will auto-detect ${DEST_BIN} when you run \`turbocraft2 design ... --mol1\` or \`turbocraft2 mol1-rank <dir>\`."
