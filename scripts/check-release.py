"""Read-only local P06 simulation."""
import argparse
from pathlib import Path

from release_gate import BASE, E, INVALID, load_report, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile", choices=(BASE, E), required=True)
    args = parser.parse_args()
    try:
        validate(load_report(args.manifest), args.profile)
    except INVALID as exc:
        parser.exit(1, f"P06 simulation blocked ({args.profile}): {exc}\n")
    print(f"P06 simulation passed ({args.profile}). publishable=false. Publication is not authorized.")


if __name__ == "__main__":
    main()
