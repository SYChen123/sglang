"""Validate the installed IBVerbs library and emit explicit MSCCL++ CMake args."""

import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

LINK_CHECK = """
#include <infiniband/verbs.h>
int main() {
    int count = 0;
    ibv_device **devices = ibv_get_device_list(&count);
    ibv_free_device_list(devices);
    return 0;
}
"""


def log(message):
    print(f"[mscclpp-ibverbs] {message}", file=sys.stderr)


def readable_file(path):
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return resolved if resolved.is_file() and os.access(resolved, os.R_OK) else None


def command_output(command):
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def configure(include_dirs, library_dirs, compiler):
    includes = [
        path
        for path in dict.fromkeys(include_dirs)
        if readable_file(path / "infiniband/verbs.h")
    ]
    if not includes:
        raise RuntimeError(
            "infiniband/verbs.h is missing or unreadable; check libibverbs-dev"
        )

    for directory in dict.fromkeys(library_dirs):
        development = directory / "libibverbs.so"
        library = readable_file(development)
        repair = library is None
        if repair:
            log(f"Missing or invalid development library: {development}")
            # Match the reference branches, but validate the SONAME target first.
            library = readable_file(directory / "libibverbs.so.1")
        if library is None:
            continue
        for include in includes:
            with tempfile.TemporaryDirectory(
                prefix="mscclpp-ibverbs-link-"
            ) as temporary:
                probe = Path(temporary) / "probe.cpp"
                probe.write_text(LINK_CHECK)
                result = subprocess.run(
                    [
                        *compiler,
                        str(probe),
                        "-I",
                        str(include),
                        str(library),
                        "-o",
                        str(Path(temporary) / "probe"),
                    ],
                    text=True,
                    capture_output=True,
                )
            if result.returncode:
                log(f"Cannot link {include} against {library}:\n{result.stderr}")
                continue
            if repair:
                if development.is_symlink():
                    development.unlink()
                # Do not overwrite an existing regular file or directory.
                development.symlink_to("libibverbs.so.1")
                log(f"Repaired {development} -> libibverbs.so.1")
            if readable_file(development) != library:
                raise RuntimeError(
                    f"IBVerbs development link validation failed: {development}"
                )
            log(
                f"Headers: {include}; library: {development} -> {library}; link check passed"
            )
            return [
                "-DMSCCLPP_USE_IB=ON",
                f"-DIBVERBS_INCLUDE_DIR={include}",
                f"-DIBVERBS_INCLUDE_DIRS={include}",
                f"-DIBVERBS_LIB_DIR={directory}",
                f"-DIBVERBS_LIBRARIES={library}",
            ]
    raise RuntimeError(
        "no linkable IBVerbs library found; check libibverbs.so/.so.1 and RDMA dependencies"
    )


def main():
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler:
        raise RuntimeError("CXX must name a C++ compiler")
    include_dirs = [Path("/usr/include"), Path("/usr/local/include")]
    library_dirs = []
    for field, paths in (("includedir", include_dirs), ("libdir", library_dirs)):
        value = command_output(["pkg-config", f"--variable={field}", "libibverbs"])
        if value:
            paths.insert(0, Path(value))
    multiarch = command_output([*compiler, "-print-multiarch"])
    if multiarch:
        library_dirs.extend(Path(root) / multiarch for root in ("/usr/lib", "/lib"))
    library_dirs.extend(
        map(
            Path,
            (
                "/usr/lib64",
                "/usr/lib",
                "/usr/local/lib64",
                "/usr/local/lib",
                "/lib64",
                "/lib",
            ),
        )
    )
    # Only flags go to stdout: the caller captures them without eval or sourcing.
    print(shlex.join(configure(include_dirs, library_dirs, compiler)))


if __name__ == "__main__":
    main()
