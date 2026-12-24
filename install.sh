#!/usr/bin/env bash
# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
# Install TurboCraft2 (an independent accelerated fork derived from BindCraft2):
#   bash install.sh [metal|cuda13|cuda12|rocm|tpu] [--no-weights] [--no-mol1] [--no-cf-af2] [--no-backend-check]
# Native Apple Silicon defaults to metal; elsewhere the accelerator is read off the driver.
# Native cf-af3 + Mol-1 weights are installed by default on CUDA/Metal (opt out with --no-mol1).
# CUDA also installs the interchain-masked cf-af2 validator. Use --no-cf-af2 to skip it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_MINIMUM=3.12
UV_VERSION=0.12.13

accelerator=""
fetch_weights=1
install_mol1=1
install_cf_af2=1
check_backend=1
for argument in "$@"; do
  case "$argument" in
    --no-weights) fetch_weights=0 ;;
    --no-mol1) install_mol1=0 ;;
    --no-cf-af2) install_cf_af2=0 ;;
    --no-backend-check) check_backend=0 ;;
    metal|cuda13|cuda12|rocm|tpu) accelerator="$argument" ;;
    cpu) echo "turbocraft2: there is no CPU installation. A trajectory folds an AlphaFold ensemble hundreds of times, which is days of processor for an hour of card, so install where there is a GPU." >&2; exit 2 ;;
    *) echo "usage: bash install.sh [metal|cuda13|cuda12|rocm|tpu] [--no-weights] [--no-mol1] [--no-cf-af2] [--no-backend-check]" >&2; exit 2 ;;
  esac
done

if [[ -z $accelerator || $accelerator == metal ]]; then
  host_os=$(uname -s 2>/dev/null || true)
  host_arch=""
  if [[ $host_os == Darwin || $accelerator == metal ]]; then
    host_arch=$(uname -m 2>/dev/null || true)
  fi
  if [[ -z $accelerator && $host_os == Darwin && $host_arch == arm64 ]]; then
    accelerator=metal
  fi
  has_vfio_tpu=0
  for vfio_dev in /sys/class/vfio-dev/vfio*; do
    [[ -r "$vfio_dev/device/vendor" ]] || continue
    vfio_vendor=$(tr '[:upper:]' '[:lower:]' < "$vfio_dev/device/vendor" 2>/dev/null | tr -d '[:space:]' || true)
    [[ $vfio_vendor == 0x1ae0 ]] || continue
    vfio_class=""
    [[ -r "$vfio_dev/device/class" ]] && vfio_class=$(tr '[:upper:]' '[:lower:]' < "$vfio_dev/device/class" 2>/dev/null | tr -d '[:space:]' || true)
    if [[ -z $vfio_class || $vfio_class == 0x12* || $vfio_class == 0xff* ]]; then
      has_vfio_tpu=1
      break
    fi
  done
  if [[ -z $accelerator && ( -n "${TPU_ACCELERATOR_TYPE:-}" || -n "${TPU_VISIBLE_CHIPS:-}" || -e /dev/accel0 || $has_vfio_tpu == 1 ) ]]; then
    accelerator=tpu
  fi
  if [[ $accelerator == metal && ( $host_os != Darwin || $host_arch != arm64 ) ]]; then
    echo "turbocraft2: Metal requires native arm64 macOS 14 or newer; use an Apple Silicon terminal and arm64 Python (not Rosetta)" >&2
    exit 2
  fi
fi

if [[ -z $accelerator ]]; then
  # nvidia-smi reports the newest CUDA its driver serves, which is what the jax wheels are built for.
  # Its banner labels that "CUDA Version" on older drivers and "CUDA UMD Version" on newer ones, so
  # both spellings are matched: missing the label reads as no driver at all, and a machine holding a
  # working card is then told its GPU is presumed to belong to its job.
  # A machine with no driver at all has no nvidia-smi, and under pipefail that is a failed pipeline
  # rather than an empty answer, so every reading of it ends in a truth this script can act on.
  cuda_major=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA[A-Z ]*Version: *\([0-9][0-9]*\).*/\1/p' | head -1 || true)
  case "${cuda_major:-none}" in
    13|14) accelerator=cuda13 ;;
    12) accelerator=cuda12 ;;
    #No driver is the ordinary case on a login node, where the card belongs to the job rather than to
    #the machine doing the installing, so this installs for a GPU and says which one it assumed. What
    #it will not do is quietly fall back to the CPU wheels, which is an installation a hundred times
    #slower than the person running it expects with nothing afterwards to say so.
    *) accelerator=cuda13; echo "turbocraft2: no NVIDIA driver here, so installing for CUDA 13 on the assumption the GPU belongs to your job; pass cuda12 instead for a V100 or older" ;;
  esac
  # CUDA 13 dropped every GPU below compute capability 7.5, and a driver serves 13 whatever card it
  # drives, so a Maxwell, Pascal or Volta card takes the CUDA 12 wheels however new its driver is.
  oldest_card=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -n | head -1 || true)
  if [[ $accelerator == cuda13 && -n $oldest_card ]] && awk "BEGIN{exit !($oldest_card < 7.5)}"; then
    echo "turbocraft2: compute capability $oldest_card is below the 7.5 CUDA 13 needs, installing CUDA 12"
    accelerator=cuda12
  fi
fi

fetch_uv() {
  # The last resort for a machine whose Python is too old, or new enough but unable to build an
  # environment because the venv module ships without ensurepip, which is most login nodes. uv builds
  # one either way, bringing its own interpreter when it has to, and needs no administrator.
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) uv_target=x86_64-unknown-linux-gnu ;;
    Linux-aarch64) uv_target=aarch64-unknown-linux-gnu ;;
    Darwin-arm64) uv_target=aarch64-apple-darwin ;;
    Darwin-x86_64) uv_target=x86_64-apple-darwin ;;
    *) echo "turbocraft2: no Python here can build an environment, and there is no uv build for $(uname -s)-$(uname -m) to build one with" >&2; exit 1 ;;
  esac
  local release="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$uv_target.tar.gz"
  local checksum=sha256sum
  command -v sha256sum > /dev/null || checksum="shasum -a 256"
  echo "turbocraft2: no Python here can build an environment, fetching uv $UV_VERSION from github.com/astral-sh/uv to build one"
  mkdir -p .bindcraft-tools
  curl -fsSL "$release" -o ".bindcraft-tools/uv-$uv_target.tar.gz"
  curl -fsSL "$release.sha256" -o ".bindcraft-tools/uv-$uv_target.tar.gz.sha256"
  (cd .bindcraft-tools && $checksum -c "uv-$uv_target.tar.gz.sha256" > /dev/null)
  tar xzf ".bindcraft-tools/uv-$uv_target.tar.gz" -C .bindcraft-tools --strip-components=1 "uv-$uv_target/uv"
}

build_environment() {
  # uv first: it needs no working venv module and brings its own interpreter, so it answers on the
  # machines the other two cannot. Then the stock venv module, then conda, which is what a machine
  # with no Python 3.12 of any kind usually does have. Each is asked for the newest interpreter it can
  # reach at or above the minimum, so a machine that has 3.14 installs on 3.14. Whichever builds it,
  # the result is ./.venv
  # with a pip inside, so everything after this is the same three commands.
  local uv="$PWD/.bindcraft-tools/uv"
  #a bare && here would be a failed list under set -e on every machine that has no uv
  if command -v uv > /dev/null 2>&1; then uv=uv; fi
  if [[ -x $uv || $uv == uv ]] && rm -rf .venv && "$uv" venv --seed --python ">=$PYTHON_MINIMUM" .venv > /dev/null 2>&1; then
    builder="$("$uv" --version 2> /dev/null | head -1)"; return 0
  fi
  for candidate in python3.14 python3.13 python3.12 python3; do
    command -v "$candidate" > /dev/null 2>&1 || continue
    "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' 2> /dev/null || continue
    rm -rf .venv
    if "$candidate" -m venv .venv > /dev/null 2>&1; then builder="$candidate -m venv"; return 0; fi
  done
  for manager in micromamba mamba conda; do
    command -v "$manager" > /dev/null 2>&1 || continue
    rm -rf .venv .bindcraft-tools/python
    if "$manager" create --yes --quiet --prefix .bindcraft-tools/python "python>=$PYTHON_MINIMUM" pip > /dev/null 2>&1 \
       && .bindcraft-tools/python/bin/python -m venv .venv > /dev/null 2>&1; then
      builder="$manager"; return 0
    fi
  done
  rm -rf .venv
  fetch_uv || return 1
  .bindcraft-tools/uv venv --seed --python ">=$PYTHON_MINIMUM" .venv || return 1
  builder="uv $UV_VERSION, downloaded"
}

# Where the installation goes: the environment that is already active, one this script built here
# before, or a new one under ./.venv built by whichever of uv, venv and conda this machine has.
python="${BINDCRAFT_PYTHON:-}"
builder=""
if [[ -z $python && -n "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]]; then python=$(command -v python3 || true); fi
if [[ -z $python && -x .venv/bin/python ]]; then python="$PWD/.venv/bin/python"; fi
if [[ -z $python ]]; then
  echo "turbocraft2: no environment active, building one in ./.venv"
  build_environment || { echo "turbocraft2: could not build an environment here with uv, venv or conda" >&2; exit 1; }
  echo "turbocraft2: environment built by $builder"
  python="$PWD/.venv/bin/python"
fi
"$python" -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' || {
  echo "turbocraft2: $("$python" -c 'import sys; print(sys.version.split()[0])') is active and TurboCraft2 needs $PYTHON_MINIMUM or newer; deactivate it and run this again to build an environment here" >&2
  exit 1
}
if [[ $accelerator == metal ]]; then
  "$python" -c 'import platform, sys
if sys.implementation.name != "cpython" or platform.system() != "Darwin" or platform.machine().lower() != "arm64":
    sys.exit("turbocraft2: Metal requires native arm64 CPython 3.12 or newer on macOS; deactivate any Rosetta/x86_64 environment")
ver_parts = [int(p) for p in (platform.mac_ver()[0] or "0").split(".") if p.isdigit()]
macos_major = ver_parts[0] if ver_parts else 0
if macos_major < 14:
    sys.exit("turbocraft2: Metal requires macOS 14 or newer")
darwin_parts = [int(p) for p in platform.release().split(".") if p.isdigit()]
darwin_ver = tuple((darwin_parts + [0, 0])[:2])
if darwin_ver >= (25, 6):
    wheel_hint = "metaljax 0.11.9+fbc7 (macOS 26.6.2+, vendored MLX minos 26.6.2)"
    if tuple((ver_parts + [0, 0, 0])[:3]) < (26, 6, 2):
        sys.exit(f"turbocraft2: detected macOS {platform.mac_ver()[0]} (Darwin {platform.release()}); metaljax 0.11.9+fbc7 requires macOS 26.6.2 or newer — please update macOS before installing")
else:
    wheel_hint = "metaljax 0.11.9+fbc3 (macOS 14-15 / 26.0-26.5)"
print(f"turbocraft2: Apple Silicon Darwin {platform.release()} -> {wheel_hint}")'
fi

echo "turbocraft2: installing for $accelerator"
"$python" -m pip install --quiet --upgrade pip
if [[ $accelerator == cuda12 ]]; then
  "$python" -m pip uninstall -y -q jax-cuda13-plugin jax-cuda13-pjrt cuequivariance-ops-cu13 cuequivariance-ops-jax-cu13 2>/dev/null || true
elif [[ $accelerator == cuda13 ]]; then
  "$python" -m pip uninstall -y -q jax-cuda12-plugin jax-cuda12-pjrt cuequivariance-ops-cu12 cuequivariance-ops-jax-cu12 2>/dev/null || true
fi
"$python" -m pip install -e ".[$accelerator]"

turbocraft2="$(dirname "$python")/turbocraft2"
if [[ $fetch_weights == 1 ]]; then "$turbocraft2" fetch-weights; fi
"$turbocraft2" --help > /dev/null

# pip, conda and uv all report success for an environment that is missing a module, and a campaign
# is where that otherwise surfaces, so every module and every checkpoint is named here instead.
selfcheck_arguments=("$accelerator")
if [[ $fetch_weights == 0 ]]; then selfcheck_arguments+=(--shipped-only); fi
if [[ ( $accelerator == metal || $accelerator == tpu ) && $check_backend == 1 ]]; then selfcheck_arguments+=(--check-backend); fi
if ! "$python" -m bindcraft.selfcheck "${selfcheck_arguments[@]}"; then
  echo "turbocraft2: the installation is incomplete, see above" >&2
  exit 1
fi
# Whether it also runs here is a different question: a login node with tight process limits cannot
# start a JAX runtime while its compute nodes are fine, so this reports rather than refuses.
if backend=$("$python" -c 'import jax; print(jax.default_backend(), len(jax.devices()))' 2>/dev/null); then
  echo "turbocraft2: jax runs here on ${backend% *}, ${backend#* } device(s)"
  if [[ $accelerator == cuda* && ${backend% *} == cpu && -n $(nvidia-smi -L 2>/dev/null) ]]; then
    echo "turbocraft2: this machine has a GPU and jax did not take it, so a campaign here would run on the CPU" >&2
  fi
else
  echo "turbocraft2: jax did not start here, which is normal on a login node; check inside your allocation with"
  echo "  python -c 'import jax; print(jax.devices())'"
fi
if [[ $install_cf_af2 == 1 && ( $accelerator == cuda12 || $accelerator == cuda13 ) ]]; then
  cf_af2_args=(scripts/install_cf_af2.sh)
  if [[ $fetch_weights == 0 ]]; then cf_af2_args+=(--no-fetch-weights); fi
  echo "turbocraft2: building cf-af2 for BF16 validation (opt out with --no-cf-af2)"
  if ! bash "${cf_af2_args[@]}"; then
    echo "turbocraft2: warning: cf-af2 installation did not complete. JAX validation remains available." >&2
    echo '  Retry bash scripts/install_cf_af2.sh on a CUDA node or pass --archs="80 89 90 120" on a build node.' >&2
  fi
fi

mol1_installed=0
if [[ $install_mol1 == 1 ]]; then
  if [[ $accelerator == rocm ]]; then
    echo "turbocraft2: skipping Mol-1 cf-af3 build on $accelerator (requires NVIDIA CUDA, Apple Silicon Metal, or Google Cloud TPU)"
  else
    mol1_args=(scripts/install_mol1.sh)
    if [[ $accelerator == tpu ]]; then mol1_args+=(--tpu "--python=$python"); fi
    if [[ $fetch_weights == 0 ]]; then mol1_args+=(--no-fetch-weights); fi
    echo "turbocraft2: building Mol-1 cf-af3 backend (opt out with --no-mol1)"
    if bash "${mol1_args[@]}"; then
      mol1_installed=1
    else
      echo "turbocraft2: warning: Mol-1 (cf-af3) build did not complete here (e.g. GPU-less login node or missing nvcc/Xcode SDK/g++); core TurboCraft2 is ready." >&2
      echo "  Run 'bash scripts/install_mol1.sh' on a GPU/TPU node (or pass '--tpu' / '--archs=\"80 89 90 120\"') to enable '--mol1'." >&2
    fi
  fi
fi

echo
echo "turbocraft2: installed, designing on $accelerator."
[[ -n "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]] || echo "  source .venv/bin/activate            # once per terminal"
echo "  turbocraft2 design examples/pdl1.json"
if [[ $mol1_installed == 1 ]]; then
  echo "  turbocraft2 design examples/pdl1.json --mol1"
fi
