"""ACI bootstrap parameter checks, compatible with Python 2.7 and Python 3.

The initial shell job runs before the Python 3.12 build images exist. Keep this
module stdlib-only and do not import the wheel validator from this entry point.
"""

from __future__ import print_function

import argparse
import hashlib
import io
import json
import os
import re
import sys

try:
    from urllib.parse import unquote, urlsplit
except ImportError:
    from urllib import unquote

    from urlparse import urlsplit

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def pins(root=ROOT):
    def read(name):
        with io.open(os.path.join(str(root), name), encoding="utf-8") as source:
            return source.read()

    project = read("python/pyproject.toml")
    kernel = read("python/sglang/kernels/aot/pyproject.toml")

    def dependency(text, name):
        match = re.search(r'^\s*"' + re.escape(name) + r'==([^"\s]+)"', text, re.M)
        if not match:
            raise ValueError("missing exact {} dependency".format(name))
        return match.group(1)

    result = {
        "torch_version": dependency(project, "torch"),
        "kernel_version": dependency(project, "sglang-kernel"),
        "flashinfer_version": dependency(project, "flashinfer_python[cu13]"),
    }
    kernel_version = re.search(r'^version\s*=\s*"([^"]+)"', kernel, re.M).group(1)
    if kernel_version != result["kernel_version"]:
        raise ValueError("sglang and AOT kernel versions differ")
    if dependency(kernel, "torch") != result["torch_version"]:
        raise ValueError("sglang and AOT Torch versions differ")
    return result


def wheel_filename(url):
    parsed = urlsplit(url)
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("wheel URL must use HTTP(S) and include a hostname")
    if parsed.username or parsed.password:
        raise ValueError("wheel URL must not contain userinfo")
    if "/" in name or "\\" in name or not name.endswith(".whl"):
        raise ValueError("wheel URL must end in a wheel filename")
    return name


def verify(args):
    result = pins()
    if not re.match(r"^[1-9][0-9]*$", args.hpc_ops_build_jobs):
        raise ValueError("hpc-ops-build-jobs must be a positive integer")
    if args.cuda != "13.0.3" or args.python != "3.12" or args.arch != "x86_64":
        raise ValueError(
            "this Ant runtime requires CUDA 13.0.3, Python 3.12 and x86_64"
        )
    if args.sglang_only == "true" and args.wheel_only != "true":
        raise ValueError("sglang-only builds cannot produce a runtime image")
    if args.skip_build == "true":
        for url in (args.sglang_url, args.kernel_url):
            wheel_filename(url)
    else:
        if args.sglang_url:
            raise ValueError("sglang-url requires skip-build=true")
        if args.kernel_url:
            if args.sglang_only == "true":
                raise ValueError("kernel-url cannot be combined with sglang-only=true")
            wheel_filename(args.kernel_url)
    digest = hashlib.sha256()
    for name in (
        "python/sglang/kernels/aot/Dockerfile",
        "python/sglang/kernels/aot/pyproject.toml",
    ):
        with open(os.path.join(ROOT, name), "rb") as source:
            digest.update(source.read())
    kernel_digest = digest.hexdigest()[:12]
    result.update(
        cuda_version="13.0",
        py_tag="cp312-cp312",
        arch=args.arch,
        base_img="registry.cn-hangzhou.aliyuncs.com/augusto/manylinux-builder",
        runtime_base_image_tag="25.08",
        deps_tag="cuda13.0-cp312-{}-{}".format(kernel_digest, args.arch),
    )
    return result


def add_verify_arguments(parser):
    parser.add_argument("--cuda", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--hpc-ops-build-jobs", default="4")
    for name in ("wheel-only", "sglang-only", "skip-build"):
        parser.add_argument("--" + name, choices=("true", "false"), required=True)
    parser.add_argument("--sglang-url", default="")
    parser.add_argument("--kernel-url", default="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_verify_arguments(parser)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args), separators=(",", ":")))
    except ValueError as exc:
        print("Invalid build input: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
