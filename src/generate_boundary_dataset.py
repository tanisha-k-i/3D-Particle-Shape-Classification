import csv
import random
from pathlib import Path

import numpy as np

from generate_shapes import (
    create_ellipsoid,
    create_platy,
)

from pointcloud import (
    volume_to_pointcloud,
    normalize_pointcloud,
)


SEED = 123
VOLUME_SIZE = 64
NUM_POINTS = 2048

random.seed(SEED)
np.random.seed(SEED)


def random_rotation_matrix():

    a, b, c = np.random.uniform(
        0,
        2 * np.pi,
        3
    )

    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(a), -np.sin(a)],
        [0, np.sin(a), np.cos(a)],
    ])

    Ry = np.array([
        [np.cos(b), 0, np.sin(b)],
        [0, 1, 0],
        [-np.sin(b), 0, np.cos(b)],
    ])

    Rz = np.array([
        [np.cos(c), -np.sin(c), 0],
        [np.sin(c), np.cos(c), 0],
        [0, 0, 1],
    ])

    return Rz @ Ry @ Rx


def rotate_pointcloud(points):

    R = random_rotation_matrix()

    return (points @ R.T).astype(
        np.float32
    )


def generate_boundary_elongated():

    minor = random.randint(8, 11)

    # Close to our 2:1 elongated threshold
    target_ratio = random.uniform(
        1.8,
        2.2
    )

    major = round(
        minor * target_ratio
    )

    volume = create_ellipsoid(
        size=VOLUME_SIZE,
        rx=major,
        ry=minor,
        rz=minor
    )

    actual_ratio = major / minor

    parameters = {
        "target_ratio": target_ratio,
        "actual_ratio": actual_ratio
    }

    return volume, parameters


def generate_boundary_platy():

    thickness = random.randint(7, 10)

    # Close to our 2:1 flatness threshold
    target_ratio = random.uniform(
        1.8,
        2.2
    )

    radius = round(
        thickness * target_ratio
    )

    volume = create_platy(
        size=VOLUME_SIZE,
        rx=radius,
        ry=radius,
        rz=thickness
    )

    actual_ratio = radius / thickness

    parameters = {
        "target_ratio": target_ratio,
        "actual_ratio": actual_ratio
    }

    return volume, parameters


def generate_boundary_dataset(
    samples_per_class=400
):

    project_root = (
        Path(__file__).resolve()
        .parent.parent
    )

    data_dir = (
        project_root /
        "data" /
        "boundary"
    )

    pointcloud_dir = (
        data_dir /
        "pointclouds"
    )

    volume_dir = (
        data_dir /
        "volumes"
    )

    pointcloud_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    volume_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    generators = {
        "elongated":
            generate_boundary_elongated,

        "platy":
            generate_boundary_platy,
    }

    rows = []

    print(
        "\nGenerating boundary dataset..."
    )

    for class_name, generator \
            in generators.items():

        print(
            f"\nClass: {class_name}"
        )

        for i in range(
            samples_per_class
        ):

            volume, parameters = (
                generator()
            )

            points = (
                volume_to_pointcloud(
                    volume,
                    NUM_POINTS
                )
            )

            points = (
                normalize_pointcloud(
                    points
                )
            )

            points = (
                rotate_pointcloud(
                    points
                )
            )

            sample_id = (
                f"boundary_"
                f"{class_name}_"
                f"{i:05d}"
            )

            pointcloud_file = (
                pointcloud_dir /
                f"{sample_id}.npy"
            )

            volume_file = (
                volume_dir /
                f"{sample_id}.npy"
            )

            np.save(
                pointcloud_file,
                points.astype(
                    np.float32
                )
            )

            np.save(
                volume_file,
                volume.astype(
                    np.uint8
                )
            )

            row = {
                "sample_id":
                    sample_id,

                "class":
                    class_name,

                "split":
                    "boundary",

                "pointcloud_file":
                    str(
                        pointcloud_file
                        .relative_to(
                            project_root
                        )
                    ),

                "volume_file":
                    str(
                        volume_file
                        .relative_to(
                            project_root
                        )
                    ),

                "num_points":
                    NUM_POINTS,
            }

            row.update(parameters)

            rows.append(row)

            if (i + 1) % 100 == 0:
                print(
                    f"Generated "
                    f"{i + 1}/"
                    f"{samples_per_class}"
                )

    metadata_file = (
        data_dir /
        "metadata.csv"
    )

    columns = sorted(
        set().union(
            *(
                row.keys()
                for row in rows
            )
        )
    )

    with open(
        metadata_file,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n======================")
    print("BOUNDARY DATA COMPLETE")
    print("======================")

    print(
        "Total boundary samples:",
        len(rows)
    )

    print(
        "Elongated:",
        sum(
            r["class"] == "elongated"
            for r in rows
        )
    )

    print(
        "Platy:",
        sum(
            r["class"] == "platy"
            for r in rows
        )
    )

    print("\nSaved to:")
    print(data_dir)


if __name__ == "__main__":

    generate_boundary_dataset(
        samples_per_class=400
    )