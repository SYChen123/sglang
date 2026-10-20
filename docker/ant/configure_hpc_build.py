"""Replace the pinned HPC-Ops setup.py's fixed build parallelism."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup_path", type=Path)
    parser.add_argument("--jobs", type=int, required=True)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be a positive integer")

    source = args.setup_path.read_text()
    original = '"-j16"'
    if source.count(original) != 1:
        raise ValueError("expected exactly one fixed -j16 argument in HPC-Ops setup.py")
    args.setup_path.write_text(source.replace(original, f'"-j{args.jobs}"', 1))
    print(f"HPC-Ops build parallelism: {args.jobs}")


if __name__ == "__main__":
    main()
