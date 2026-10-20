#!/bin/bash
# Optional internal additions; existing engine dependency versions are constraints.
set -euo pipefail

# Both image targets export this bundle, including community builds. Retain
# internal roots and add Ubuntu's public roots before downloading internal tools.
# Some bases symlink both names to the same file; never append a file to itself.
system_ca=/etc/ssl/certs/ca-certificates.crt
runtime_ca=/etc/ssl/certs/ca-bundle.crt
test -s "${system_ca}"
if ! [ "${system_ca}" -ef "${runtime_ca}" ]; then
    if [ -f "${runtime_ca}" ]; then
        cat "${system_ca}" >> "${runtime_ca}"
    else
        cat "${system_ca}" > "${runtime_ca}"
    fi
fi
export CURL_CA_BUNDLE="${runtime_ca}" REQUESTS_CA_BUNDLE="${runtime_ca}"

if [ "${INSTALL_ANT_RUNTIME:-0}" != "1" ]; then
    exit 0
fi
[ "$(uname -m)" = "x86_64" ]
: "${RUNTIME_VERSION:?}" "${RUNTIME_LLM_VERSION:?}"
case "${RUNTIME_VERSION}:${RUNTIME_LLM_VERSION}" in
    *[!0-9A-Za-z.:_-]*) echo 'Invalid runtime version' >&2; exit 1 ;;
esac

# NGC images may configure constraints for the preinstalled system environment.
# Our separate /opt/sglang venv must use the target branch's resolved versions.
unset PIP_CONSTRAINT UV_CONSTRAINT
export PIP_INDEX_URL="${PIP_DEFAULT_INDEX:-https://pypi.antfin-inc.com/simple}"
constraints=$(mktemp)
python3 - <<'PY' > "${constraints}"
from importlib.metadata import distributions

for name, version in sorted(
    (item.metadata["Name"], item.version)
    for item in distributions()
    if item.metadata["Name"]
):
    print(f"{name}=={version}")
PY
trap 'rm -f "${constraints}"' EXIT

apt-get update
apt-get install -y --no-install-recommends gdb jq ffmpeg unzip ca-certificates
mkdir -p /home/admin/runtime /home/admin/logs
ln -sfn /opt/sglang /opt/conda
ln -sfn /home/admin/logs /logs

artifact_base=https://artifacts.antgroup-inc.cn/artifact/repositories
for component in serving_runtime serving_runtime_llm; do
    if [ "${component}" = serving_runtime ]; then
        version=${RUNTIME_VERSION}
    else
        version=${RUNTIME_LLM_VERSION}
    fi
    archive=$(mktemp)
    curl --fail --location --retry 3 "${artifact_base}/zark-common/${component}/${version}/${component}-${version}.tar" -o "${archive}"
    tar -xf "${archive}" -C /home/admin/runtime
    rm -f "${archive}"
done

# Resolve new internal tooling against frozen engine dependencies. A conflict
# must fail the build instead of upgrading/downgrading Torch, NumPy, etc.
# Router 0.1.9 is already installed from the same wheel as the public branch.
python3 -m pip install --no-cache-dir --constraint "${constraints}" \
    pystack-debugger py-spy concurrent_log_handler cryptography pillow-heif \
    "${artifact_base}/simple-dev/model-manager/model-manager-0.0.2.tar.gz" \
    aistudio-modelhub==0.0.0.6

# The internal decoder is an additional package on x86_64; constraints prevent
# replacing any version already selected by the target branch.
python3 -m pip install --no-cache-dir --no-deps --constraint "${constraints}" \
    http://dmsint.cn-hangzhou.alipay.aliyun-inc.com/noao/yuhong.gyh/decord2_fix/decord2-2.1.0-cp312-cp312-manylinux_2_28_x86_64.whl

curl --fail --location --retry 3 \
    https://artifacts.antgroup-inc.cn/t/MAIN_SITE/artifact/repositories/ant-common/antregistry/modctl/0.1.2/modctl-0.1.2-linux-amd64.deb -o /tmp/modctl.deb
dpkg -i /tmp/modctl.deb
curl --fail --location --retry 3 \
    https://gosspublic.alicdn.com/ossutil/v2/2.1.1/ossutil-2.1.1-linux-amd64.zip -o /tmp/ossutil.zip
unzip -o /tmp/ossutil.zip -d /usr/local
chmod +x /usr/local/ossutil-2.1.1-linux-amd64/ossutil
ln -sfn /usr/local/ossutil-2.1.1-linux-amd64/ossutil /usr/local/bin/ossutil

cp /tmp/ant_cuda_compat.sh /root/.update_cuda_compat.sh
printf '\n. /root/.update_cuda_compat.sh\n' >> /root/.bashrc
rm -f /tmp/modctl.deb /tmp/ossutil.zip
rm -rf /var/lib/apt/lists/*
