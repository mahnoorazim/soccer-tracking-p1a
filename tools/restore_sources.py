"""Rebuild source paths in a NEW directory without running any recovered code."""
import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New, empty project directory to create")
    target = parser.parse_args().destination.expanduser().resolve()
    if target.is_relative_to(ROOT):
        parser.error("Choose a new directory outside this repository")
    pending = {}
    with (ROOT / "docs/source-map.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            src = (ROOT / row["source"]).resolve()
            dest = (target / row["vm_path"]).resolve()
            if not src.is_relative_to(ROOT) or not dest.is_relative_to(target) or dest in pending:
                raise ValueError("Invalid or duplicate source map path")
            data = src.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {src}")
            pending[dest] = data
    target.mkdir(parents=True, exist_ok=False)
    for dest, data in pending.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(data)
    print(f"Restored {len(pending)} paths to {target}")

if __name__ == "__main__":
    main()
