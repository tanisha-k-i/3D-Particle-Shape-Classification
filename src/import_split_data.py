"""Assemble the original data layout from the four Drive split folders."""

import argparse
import shutil
from pathlib import Path


EXPECTED = {
    "Training_Data": 5600,
    "Validation_Data": 1200,
    "Testing_Data": 1200,
    "Boundary_Data": 800,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission_folder", type=Path, help="Folder containing the four data folders")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for folder, count in EXPECTED.items():
        source = args.submission_folder / folder
        destination = root / "data" / ("boundary" if folder == "Boundary_Data" else "full")
        if not source.is_dir():
            raise FileNotFoundError(f"Missing {source}")
        for kind in ("pointclouds", "volumes"):
            files = sorted((source / kind).glob("*.npy"))
            if len(files) != count:
                raise ValueError(f"{source / kind}: expected {count} .npy files, found {len(files)}")
            target = destination / kind
            target.mkdir(parents=True, exist_ok=True)
            for file in files:
                output = target / file.name
                if not output.exists():
                    shutil.copy2(file, output)
        print(f"Imported {count} samples from {folder}")
    print("Data are ready under data/full and data/boundary.")


if __name__ == "__main__":
    main()
