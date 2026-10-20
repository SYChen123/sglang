"""Validate Ant build inputs against the checked-out branch, without importing torch."""

import argparse
import email
import json
import re
import sys
import zipfile
from pathlib import Path

from build_parameters import add_verify_arguments, pins, verify, wheel_filename

ROOT = Path(__file__).resolve().parents[2]


def check_wheel(path, package, root=ROOT):
    expected = pins(root)
    with zipfile.ZipFile(path) as wheel:
        members = wheel.namelist()
        metadata = [name for name in members if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ValueError("wheel must contain exactly one METADATA file")
        meta = email.message_from_bytes(wheel.read(metadata[0]))
        wheel_meta = email.message_from_bytes(
            wheel.read(metadata[0].removesuffix("METADATA") + "WHEEL")
        )
    compatible = False
    pure_python = False
    for tag in wheel_meta.get_all("Tag", []):
        python_tag, abi, platform = tag.split("-")
        pure_python |= (
            "py3" in python_tag.split(".") and abi == "none" and platform == "any"
        )
        native_python = python_tag == "cp312" and abi in ("cp312", "abi3")
        stable_python = (
            re.fullmatch(r"cp3[0-9]+", python_tag)
            and abi == "abi3"
            and 310 <= int(python_tag[2:]) <= 312
        )
        linux = any(
            item.startswith(("linux_", "manylinux")) and item.endswith("_x86_64")
            for item in platform.split(".")
        )
        compatible |= bool((native_python or stable_python) and linux)
    if package == "sglang":
        if not pure_python or wheel_meta.get("Root-Is-Purelib", "").lower() != "true":
            raise ValueError("sglang must be a pure Python wheel (py3-none-any)")
        if any(
            re.search(r"\.(?:so(?:\.[0-9]+)*|pyd|dylib)$", name) for name in members
        ):
            raise ValueError("sglang wheel must not contain native extensions")
    elif not compatible:
        raise ValueError("wheel must support CPython 3.12 on Linux x86_64")
    if re.sub(r"[-_.]+", "-", meta["Name"].lower()) != package:
        raise ValueError(f"expected a {package} wheel")
    requirements = meta.get_all("Requires-Dist", [])
    for name, version in (
        ("torch", expected["torch_version"]),
        ("sglang-kernel", expected["kernel_version"]),
    ):
        if name == package:
            continue
        pattern = r"^" + name + r"\s*==\s*" + re.escape(version) + r"(?:\s|;|$)"
        if not any(
            re.search(pattern, item.replace("(", "").replace(")", ""))
            for item in requirements
        ):
            raise ValueError(f"wheel must require {name}=={version}")
    if package == "sglang-kernel":
        if meta["Version"].split("+", 1)[0] != expected["kernel_version"]:
            raise ValueError("kernel wheel version differs from the target branch")
        if "+" in meta["Version"] and not meta["Version"].endswith("+cu130"):
            raise ValueError("expected a CUDA 13.0 kernel wheel")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify_parser = commands.add_parser("verify")
    add_verify_arguments(verify_parser)
    check_parser = commands.add_parser("check-wheel")
    check_parser.add_argument("package", choices=("sglang", "sglang-kernel"))
    check_parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "verify":
            print(json.dumps(verify(args), separators=(",", ":")))
        else:
            check_wheel(args.path, args.package)
    except (ValueError, zipfile.BadZipFile) as exc:
        print(f"Invalid build input: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
