"""Overlay validated wheels without resolving or replacing engine dependencies."""

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

from build_config import check_wheel, pins, wheel_filename
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


def check_runtime():
    if (
        sys.version_info[:2] != (3, 12)
        or sys.platform != "linux"
        or platform.machine() != "x86_64"
    ):
        raise ValueError("base image requires Python 3.12 on Linux x86_64")
    import torch

    if str(torch.version.cuda).split(".")[:2] != ["13", "0"]:
        raise ValueError("base image requires a CUDA 13.0 build of Torch")


def check_requirements(meta, planned):
    """Check active direct requirements against the final overlay environment.

    The release base installs sglang[all]. Expand self-referencing extras such
    as sglang[diffusion], without re-solving or changing any installed package.
    """
    python_version = ".".join(map(str, sys.version_info[:3]))
    if python_version not in SpecifierSet(meta.get("Requires-Python", "")):
        raise ValueError(f"{meta['Name']} wheel does not support this Python version")
    own_name = canonicalize_name(meta["Name"])
    requirements = [Requirement(item) for item in meta.get_all("Requires-Dist", [])]
    pending = ["", "all"] if own_name == "sglang" else [""]
    checked_extras = set()
    while pending:
        extra = pending.pop()
        if extra in checked_extras:
            continue
        checked_extras.add(extra)
        for requirement in requirements:
            if requirement.marker and not requirement.marker.evaluate({"extra": extra}):
                continue
            name = canonicalize_name(requirement.name)
            if requirement.url:
                raise ValueError(f"cannot verify direct-URL dependency for {name}")
            if name == own_name:
                pending.extend(requirement.extras - checked_extras)
            try:
                version = (
                    planned[name]
                    if name in planned
                    else importlib.metadata.version(name)
                )
            except importlib.metadata.PackageNotFoundError as exc:
                raise ValueError(
                    f"base image is missing required package {name}"
                ) from exc
            if not requirement.specifier.contains(version, prereleases=True):
                raise ValueError(
                    f"{meta['Name']} requires {name}{requirement.specifier}, "
                    f"but the overlay would contain {version}"
                )


def main():
    expected = pins()
    for name, version in (
        ("torch", expected["torch_version"]),
        ("sglang-kernel", expected["kernel_version"]),
        ("flashinfer-python", expected["flashinfer_version"]),
        ("sglang-router", "0.1.9"),
    ):
        installed = importlib.metadata.version(name).split("+", 1)[0]
        if installed != version:
            raise ValueError(
                f"base image requires {name}=={version}, found {installed}"
            )
    check_runtime()
    requested = [
        (package, os.environ.get(variable, ""))
        for package, variable in (
            ("sglang", "SGLANG_WHL_URL"),
            ("sglang-kernel", "SGLANG_KERNEL_WHL_URL"),
        )
        if os.environ.get(variable)
    ]
    if not requested:
        raise ValueError("provide at least one wheel URL")
    with tempfile.TemporaryDirectory() as directory:
        wheels = []
        metadata = {}
        # Validate all inputs before changing either installed package.
        for package, url in requested:
            path = Path(directory) / wheel_filename(url)
            with urlopen(url, timeout=300) as response, path.open("wb") as output:
                shutil.copyfileobj(response, output)
            metadata[package] = check_wheel(path, package)
            wheels.append(str(path))
        # For a kernel-only update, check the SGLang already in the base too.
        if "sglang" not in metadata:
            metadata["sglang"] = importlib.metadata.metadata("sglang")
        planned = {name: meta["Version"] for name, meta in metadata.items()}
        for meta in metadata.values():
            check_requirements(meta, planned)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                *wheels,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
