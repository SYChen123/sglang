#!/bin/bash
# Run inside the kernel deps image, with the repository checked out.
set -euo pipefail
shopt -s nullglob

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin="${PYTHON_ROOT_PATH:?}/bin/python"
artifact_root="${ACB_BUILD_DIR:?}/code-repo/aci/artifacts"
log_dir="${artifact_root}/build_logs"
mkdir -p "${artifact_root}/sgl_kernel" "${artifact_root}/sglang" "${log_dir}"
# These are generated artifacts only. A retry must not publish a previous wheel
# or the marker left by a previous sglang-only build.
rm -f "${artifact_root}/sgl_kernel/"*.whl "${artifact_root}/sgl_kernel/SKIPPED.txt" \
    "${artifact_root}/sglang/"*.whl "${log_dir}/"*.log
build_output=$(mktemp -d "${ACB_BUILD_DIR}/ant-wheels.XXXXXX")
cache_ready=false

finish() {
    local status=$?
    if [ "${cache_ready}" = true ]; then
        # Do not reset a shared cache's counters: other builds may be using it.
        {
            ccache --show-stats
            if [ -f "${CCACHE_STATSLOG}" ]; then
                ccache --show-log-stats
            fi
        } 2>&1 | tee -a "${log_dir}/cache.log" || true
    fi
    rm -rf "${build_output}"
    return "${status}"
}
trap finish EXIT

run_logged() {
    local phase=$1 started=${SECONDS} status=0
    shift
    printf '[ant-build] Starting %s; full log: %s/%s.log\n' "${phase}" "${log_dir}" "${phase}"
    # pipefail preserves build failures, including when the filter succeeds.
    "$@" 2>&1 | tee "${log_dir}/${phase}.log" | "${python_bin}" "${repo_root}/docker/ant/filter_build_log.py" || status=$?
    printf '[ant-build] %s finished in %ss (exit %s)\n' "${phase}" "$((SECONDS - started))" "${status}"
    return "${status}"
}

publish_wheel() {
    local package=$1 output_dir=$2 destination=$3
    local wheels=("${output_dir}/"*.whl)
    if [ "${#wheels[@]}" -ne 1 ] || [ ! -f "${wheels[0]}" ]; then
        echo "Expected exactly one ${package} wheel in ${output_dir}; found ${#wheels[@]}" >&2
        return 1
    fi
    "${python_bin}" "${repo_root}/docker/ant/build_config.py" check-wheel "${package}" "${wheels[0]}"
    cp "${wheels[0]}" "${destination}/"
}

download_wheel() {
    # URLs stay in environment variables, out of command arguments and logs.
    "${python_bin}" - "${repo_root}" "${artifact_root}" "$1" <<'PY'
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

repo, artifacts = map(Path, sys.argv[1:3])
sys.path.insert(0, str(repo / "docker/ant"))
from build_config import check_wheel, wheel_filename

package = sys.argv[3]
variable, directory = {
    "sglang": ("SGLANG_WHL_URL", "sglang"),
    "sglang-kernel": ("SGLANG_KERNEL_WHL_URL", "sgl_kernel"),
}[package]
url = os.environ[variable]
with tempfile.TemporaryDirectory(prefix="wheel-download-", dir=artifacts) as temporary:
    path = Path(temporary) / wheel_filename(url)
    with urlopen(url, timeout=300) as response, path.open("wb") as output:
        shutil.copyfileobj(response, output)
    check_wheel(path, package, repo)
    path.replace(artifacts / directory / path.name)
PY
}

if [ "${SKIP_BUILD_STAGE:-false}" = "true" ]; then
    printf '[ant-build] Using prebuilt wheels; compilation skipped.\n' | tee "${log_dir}/prebuilt.log"
    # Always republish artifacts so downstream jobs have valid outputs.
    download_wheel sglang
    download_wheel sglang-kernel
    exit 0
fi

export PATH="${PYTHON_ROOT_PATH}/bin:${PATH}"
cache_root="${ANT_BUILD_CACHE_ROOT:-${ACI_CACHE_DIR:-/.cache/daily/cuda-13.0}}"
kernel_cache_key=$("${python_bin}" "${repo_root}/docker/ant/build_cache.py")
export CCACHE_DIR="${cache_root}/ccache/${kernel_cache_key}"
export CCACHE_BASEDIR="${repo_root}"
export CCACHE_MAXSIZE="${ANT_CCACHE_MAXSIZE:-10G}"
export CCACHE_COMPILERCHECK=content
export CCACHE_COMPRESS=true
export CCACHE_STATSLOG="${log_dir}/ccache-stats.log"
unset CCACHE_READONLY CCACHE_READONLY_DIRECT
export CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS:-24}"
export CMAKE_ARGS="${CMAKE_ARGS:-} -DSGL_KERNEL_COMPILE_THREADS=${NVCC_THREADS:-4} -DGITHUB_ARTIFACTORY=${GITHUB_ARTIFACTORY:-github.com}"
export CMAKE_C_COMPILER_LAUNCHER=ccache
export CMAKE_CXX_COMPILER_LAUNCHER=ccache
export CMAKE_CUDA_COMPILER_LAUNCHER=ccache
mkdir -p "${CCACHE_DIR}"
cache_ready=true
{
    printf '[ant-build] ccache: %s; max size: %s; compiler check: %s\n' "${CCACHE_DIR}" "${CCACHE_MAXSIZE}" "${CCACHE_COMPILERCHECK}"
    ccache --show-stats
} | tee "${log_dir}/cache.log"

# Torch 2.14.1 requires setuptools>=77.0.3. Prepare and build the inexpensive
# Python wheel first so missing build dependencies fail before CUDA compilation.
cd "${repo_root}/python"
cp ../README.md ../LICENSE .
"${python_bin}" -m pip install build wheel 'setuptools>=77.0.3' 'setuptools-scm>=8.0' 'setuptools-rust>=1.11'
# Never discover or compile Rust, even if the caller exported another setting.
export SGLANG_BUILD_RUST_EXTS=none
run_logged sglang "${python_bin}" -m build --wheel --no-isolation --outdir "${build_output}/sglang"
publish_wheel sglang "${build_output}/sglang" "${artifact_root}/sglang"

if [ "${BUILD_SGLANG_WHL_ONLY:-false}" != "true" ]; then
    if [ -n "${SGLANG_KERNEL_WHL_URL:-}" ]; then
        printf '[ant-build] Reusing the validated prebuilt kernel wheel; CUDA compilation skipped.\n'
        run_logged kernel-reuse download_wheel sglang-kernel
    else
        cd "${repo_root}/python/sglang/kernels/aot"
        run_logged kernel "${python_bin}" -m uv build --python "${python_bin}" --wheel -Cbuild-dir=build . --color=always --no-build-isolation --out-dir "${build_output}/sgl_kernel"
        PYTHON="${python_bin}" bash ./rename_wheels.sh "${build_output}/sgl_kernel"
        publish_wheel sglang-kernel "${build_output}/sgl_kernel" "${artifact_root}/sgl_kernel"
    fi
else
    # A real marker, rather than a zero-byte file disguised as an installable wheel.
    printf 'Kernel build skipped; this artifact is not a wheel.\n' > "${artifact_root}/sgl_kernel/SKIPPED.txt"
fi
