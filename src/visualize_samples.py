from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "pilot"


def visualize_one_per_class():

    df = pd.read_csv(DATA_DIR / "metadata.csv")

    classes = [
        "spherical",
        "angular",
        "elongated",
        "platy"
    ]

    fig = plt.figure(figsize=(10, 10))

    for i, class_name in enumerate(classes):

        class_rows = df[df["class"] == class_name]

        sample = class_rows.sample(
            n=1,
            random_state=42
        ).iloc[0]

        points = np.load(
            PROJECT_ROOT / sample["pointcloud_file"]
        )

        ax = fig.add_subplot(
            2,
            2,
            i + 1,
            projection="3d"
        )

        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            s=2
        )

        ax.set_title(class_name)

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_one_per_class()