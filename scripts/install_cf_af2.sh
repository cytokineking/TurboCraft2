#!/usr/bin/env bash
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).
# Build the interchain-masked cf-af2 validator from sokrypton/colabfold-cuda
# (Sergey Ovchinnikov, THE BEER-WARE LICENSE, Revision 42).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="$REPO_ROOT/.bindcraft-tools"
SRC_DIR="$TOOLS_DIR/colabfold-cuda-af2"
DEST_BIN="$TOOLS_DIR/cf-af2"
MARKER="$DEST_BIN.interchain_masked"
PATCH="$REPO_ROOT/scripts/patches/cf_af2_mask_template_interchain.patch"
REF=d872f8d3ad313fdace53d6fec3b1132754aaed62
FETCH_WEIGHTS=1
WEIGHTS_DIR="${BC2_CFAF2_WEIGHTS:-${LOCALFOLD_WEIGHTS_DIR:-}}"
ARCHS=""
for arg in "$@"; do
  case "$arg" in
    --no-fetch-weights) FETCH_WEIGHTS=0 ;;
    --weights-dir=?*) WEIGHTS_DIR="${arg#*=}" ;;
    --ref=?*) REF="${arg#*=}" ;;
    --archs=?*) ARCHS="${arg#*=}"; ARCHS="${ARCHS//,/ }" ;;
    -h|--help)
      echo 'usage: bash scripts/install_cf_af2.sh [--no-fetch-weights] [--weights-dir=DIR] [--ref=GIT_REF] [--archs="80 89 90 120"]'
      echo 'Build cf-af2 for Linux CUDA. For a custom weight root, also set BC2_CFAF2_WEIGHTS at runtime.'
      exit 0 ;;
    *) echo "Unknown option $arg" >&2; exit 2 ;;
  esac
done

die() { echo "cf-af2: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux ]] || die "Linux with the CUDA toolkit is required."
command -v git >/dev/null || die "git is required."
command -v g++ >/dev/null || die "g++ is required."
[[ -r "$PATCH" ]] || die "Missing $PATCH"
if [[ -z "$ARCHS" ]]; then
  caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
  [[ -n "${caps//[[:space:]]/}" ]] || die 'No visible GPU. Pass --archs="80 89 90 120" on a build node.'
fi

# Select a complete toolkit ahead of any compiler-only nvcc in a JAX venv.
# Prefer development symlinks, then accept versioned CUDA 12/13 libraries.
candidates=()
[[ -z "${CUDA_HOME:-}" ]] || candidates+=("$CUDA_HOME/bin/nvcc")
candidates+=(/usr/local/cuda/bin/nvcc /usr/local/cuda-13*/bin/nvcc /usr/local/cuda-12*/bin/nvcc)
if command -v nvcc >/dev/null; then candidates+=("$(command -v nvcc)"); fi
for py in "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$REPO_ROOT/.venv/bin/python" "$(command -v python3 || true)"; do
  [[ -x "$py" ]] || continue
  while IFS= read -r py_nvcc; do
    [[ -n "$py_nvcc" ]] && candidates+=("$py_nvcc")
  done < <("$py" -c 'import pathlib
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
libdir=""
for suffix in "" .13 .12; do
  for nvcc in "${candidates[@]}"; do
    [[ -x "$nvcc" ]] || continue
    root="$(dirname "$(dirname "$(readlink -f "$nvcc")")")"
    for dir in "$root/lib64" "$root/lib" "$root/targets/x86_64-linux/lib" "$root/targets/sbsa-linux/lib"; do
      if [[ -e "$dir/libcublas.so$suffix" && -e "$dir/libcublasLt.so$suffix" ]]; then
        libdir="$dir"
        break 3
      fi
    done
  done
done
[[ -n "$libdir" ]] || die "Set CUDA_HOME to a toolkit containing nvcc, cuBLAS and cuBLASLt."
export CUDA_HOME="$root" PATH="$root/bin:$PATH"
export LIBRARY_PATH="$libdir${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ ! -f "$root/include/cupti.h" && -f "$root/extras/CUPTI/include/cupti.h" ]]; then
  export CPATH="$root/extras/CUPTI/include${CPATH:+:$CPATH}"
  export LIBRARY_PATH="$root/extras/CUPTI/lib64:$LIBRARY_PATH"
fi
python3 -c 'import ctypes; ctypes.CDLL("libzstd.so.1")' || die "Install Python 3 and libzstd.so.1 (e.g. libzstd1)."

mkdir -p "$TOOLS_DIR"
stage="$(mktemp -d "$TOOLS_DIR/.cf-af2.XXXXXXXX")"
trap 'rm -rf "$stage"' EXIT
if [[ -n "$suffix" ]]; then
  # Keep linker-only shims out of the toolkit and the parent JAX process.
  for lib in libcublas libcublasLt; do
    ln -s "$libdir/$lib.so$suffix" "$stage/$lib.so"
  done
  export LIBRARY_PATH="$stage:$LIBRARY_PATH"
fi

if [[ ! -d "$SRC_DIR/.git" ]]; then
  git clone https://github.com/sokrypton/colabfold-cuda.git "$SRC_DIR"
fi
# Invalidate the old marker before touching the launcher's build tree.
rm -f "$MARKER"
(
  cd "$SRC_DIR"
  if git rev-parse --verify HEAD:af2/src/templates.cuh >/dev/null 2>&1; then
    git restore --source=HEAD --worktree -- af2/src/templates.cuh
  fi
  if [[ ! "$REF" =~ ^[0-9a-f]{40}$ ]] || ! git cat-file -e "$REF^{commit}" 2>/dev/null; then
    git fetch origin "$REF"
    REF=FETCH_HEAD
  fi
  git checkout --detach "$REF"
  git submodule update --init --recursive
  git apply --check "$PATCH"
  git apply "$PATCH"
  args=("--cuda-home=$root" "--rpath=$libdir")
  if [[ -n "$ARCHS" ]]; then args+=("--archs=$ARCHS"); fi
  bash build.sh af2 "${args[@]}"
  git apply --reverse --check "$PATCH"
)
built="$SRC_DIR/cf-af2"
[[ -x "$built" ]] || die "The build did not produce $built"
verify() {
  local help
  help="$(env -u LD_LIBRARY_PATH "$1" --help 2>&1)" && [[ "$help" == *--model* ]]
}
if verify "$built"; then
  ln -s "$built" "$stage/cf-af2"
else
  {
    printf '#!/usr/bin/env bash\n'
    printf 'LD_LIBRARY_PATH=%q"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec %q "$@"\n' "$libdir" "$built"
  } > "$stage/cf-af2"
  chmod +x "$stage/cf-af2"
  verify "$stage/cf-af2" || die "The built cf-af2 failed its isolated --help check."
fi
mv -f "$stage/cf-af2" "$DEST_BIN"
verify "$DEST_BIN" || die "The installed launcher failed its isolated --help check."
bin_sha="$(python3 -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).resolve().read_bytes()).hexdigest())' "$DEST_BIN")"
printf '%s %s\n' "$bin_sha" "$(git -C "$SRC_DIR" rev-parse HEAD)" > "$stage/marker"
mv -f "$stage/marker" "$MARKER"
echo "Installed interchain-masked $DEST_BIN"

if [[ "$FETCH_WEIGHTS" == 1 ]]; then
  fetcher="$SRC_DIR/cpp/featurise/fetch-weights"
  [[ -x "$fetcher" ]] || die "Missing $fetcher"
  models=(model_1_ptm model_2_ptm model_1_multimer_v3 model_2_multimer_v3
          model_3_multimer_v3 model_4_multimer_v3 model_5_multimer_v3)
  if [[ -n "$WEIGHTS_DIR" ]]; then
    mkdir -p "$WEIGHTS_DIR"
    "$fetcher" "--weights-dir=$WEIGHTS_DIR" "${models[@]}"
  else
    "$fetcher" "${models[@]}"
  fi
fi
