from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "pilot"


def get_axis_ratios(points):
    # Centre point cloud
    points = points - points.mean(axis=0)

    # PCA using covariance matrix
    covariance = np.cov(points.T)

    eigenvalues, _ = np.linalg.eigh(covariance)

    # Largest → smallest
    eigenvalues = np.sort(eigenvalues)[::-1]

    # Axis lengths are proportional to sqrt(eigenvalues)
    axes = np.sqrt(eigenvalues)

    major = axes[0]
    middle = axes[1]
    minor = axes[2]

    elongation = major / middle
    flatness = middle / minor

    return major, middle, minor, elongation, flatness


def main():

    df = pd.read_csv(DATA_DIR / "metadata.csv")

    print("\nSHAPE RATIO CHECK")
    print("========================")

    for class_name in [
        "spherical",
        "angular",
        "elongated",
        "platy"
    ]:

        rows = df[df["class"] == class_name]

        elongations = []
        flatnesses = []

        for _, row in rows.iterrows():

            points = np.load(
                PROJECT_ROOT / row["pointcloud_file"]
            )

            _, _, _, elongation, flatness = \
                get_axis_ratios(points)

            elongations.append(elongation)
            flatnesses.append(flatness)

        print(f"\n{class_name.upper()}")

        print(
            "Average elongation:",
            round(np.mean(elongations), 2)
        )

        print(
            "Average flatness:",
            round(np.mean(flatnesses), 2)
        )


if __name__ == "__main__":
    main()