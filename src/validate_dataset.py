from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "full"


def validate_dataset():
    metadata_file = DATA_DIR / "metadata.csv"

    df = pd.read_csv(metadata_file)

    print("\n============================")
    print("DATASET VALIDATION")
    print("============================")

    print("\nTotal samples:", len(df))

    print("\nClass counts:")
    print(df["class"].value_counts())

    print("\nSplit counts:")
    print(df["split"].value_counts())

    # Check duplicate IDs
    duplicate_count = df["sample_id"].duplicated().sum()

    print("\nDuplicate sample IDs:", duplicate_count)

    errors = []

    for _, row in df.iterrows():

        pointcloud_path = PROJECT_ROOT / row["pointcloud_file"]
        volume_path = PROJECT_ROOT / row["volume_file"]

        # Check files exist
        if not pointcloud_path.exists():
            errors.append(
                f"Missing pointcloud: {pointcloud_path}"
            )
            continue

        if not volume_path.exists():
            errors.append(
                f"Missing volume: {volume_path}"
            )
            continue

        # Load files
        points = np.load(pointcloud_path)
        volume = np.load(volume_path)

        # Check expected shape
        if points.shape != (2048, 3):
            errors.append(
                f"{row['sample_id']} bad pointcloud shape: "
                f"{points.shape}"
            )

        if volume.shape != (64, 64, 64):
            errors.append(
                f"{row['sample_id']} bad volume shape: "
                f"{volume.shape}"
            )

        # Check NaN / infinity
        if not np.isfinite(points).all():
            errors.append(
                f"{row['sample_id']} contains invalid point values"
            )

    print("\n============================")

    if len(errors) == 0:
        print("VALIDATION PASSED ✅")
        print("All dataset files look correct.")
    else:
        print("VALIDATION FAILED ❌")

        for error in errors:
            print(error)


if __name__ == "__main__":
    validate_dataset()