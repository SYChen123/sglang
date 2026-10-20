"""Namespace persistent build caches by the active wheel ABI and toolchain."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sysconfig

from build_parameters import pins


def cache_keys():
    expected = pins()
    torch_version = importlib.metadata.version("torch")
    if torch_version.split("+", 1)[0] != expected["torch_version"]:
        raise ValueError("build image Torch version differs from the target branch")
    identity = {
        "schema": 1,
        "python_abi": sysconfig.get_config_var("SOABI"),
        "machine": platform.machine(),
        "torch": torch_version,
        "cuda": subprocess.check_output(["nvcc", "--version"], text=True),
    }

    def digest(values):
        return hashlib.sha256(
            json.dumps(values, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]

    return "kernel-" + digest(identity)


if __name__ == "__main__":
    print(cache_keys())
