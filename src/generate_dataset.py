import csv
import random
from pathlib import Path

import numpy as np

from generate_shapes import (
    create_sphere,
    create_ellipsoid,
    create_platy,
    create_blocky,
)

from pointcloud import (
    volume_to_pointcloud,
    normalize_pointcloud,
)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SEED = 42
VOLUME_SIZE = 64
NUM_POINTS = 2048

random.seed(SEED)
np.random.seed(SEED)



# RANDOM 3D ROTATION


def random_rotation_matrix():
    """
    Create a random 3D rotation matrix.
    """

    a, b, c = np.random.uniform(0, 2 * np.pi, 3)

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
    """
    Rotate particle randomly in 3D.
    """

    R = random_rotation_matrix()

    return (points @ R.T).astype(np.float32)


# RANDOM PARTICLE GENERATORS


def generate_spherical():
    radius = random.randint(12, 20)

    volume = create_sphere(
        size=VOLUME_SIZE,
        radius=radius
    )

    parameters = {
        "radius": radius
    }

    return volume, parameters


def generate_elongated():
    minor = random.randint(6, 10)

    aspect_ratio = random.uniform(2.0, 5.0)

    major = min(
        int(minor * aspect_ratio),
        27
    )

    volume = create_ellipsoid(
        size=VOLUME_SIZE,
        rx=major,
        ry=minor,
        rz=minor
    )

    parameters = {
        "major_axis": major,
        "minor_axis": minor,
        "aspect_ratio": major / minor
    }

    return volume, parameters


def generate_platy():
    thickness = random.randint(4, 8)

    flatness_ratio = random.uniform(2.5, 5.0)

    radius = min(
        int(thickness * flatness_ratio),
        26
    )

    volume = create_platy(
        size=VOLUME_SIZE,
        rx=radius,
        ry=radius,
        rz=thickness
    )

    parameters = {
        "radius_xy": radius,
        "thickness": thickness,
        "flatness_ratio": radius / thickness
    }

    return volume, parameters


def generate_angular():
    rx = random.randint(12, 19)
    ry = random.randint(12, 19)
    rz = random.randint(12, 19)

    exponent = random.uniform(3.5, 7.0)

    volume = create_blocky(
        size=VOLUME_SIZE,
        rx=rx,
        ry=ry,
        rz=rz,
        exponent=exponent
    )

    parameters = {
        "rx": rx,
        "ry": ry,
        "rz": rz,
        "block_exponent": exponent
    }

    return volume, parameters


GENERATORS = {
    "spherical": generate_spherical,
    "angular": generate_angular,
    "elongated": generate_elongated,
    "platy": generate_platy,
}


# DATA SPLIT


def assign_split(index, total):
    """
    70% train
    15% validation
    15% test
    """

    train_end = int(total * 0.70)
    validation_end = int(total * 0.85)

    if index < train_end:
        return "train"

    elif index < validation_end:
        return "validation"

    else:
        return "test"



# MAIN DATASET CREATOR


def generate_dataset(
    particles_per_class=2000,
    dataset_name="full"
):

    project_root = Path(__file__).resolve().parent.parent

    data_dir = project_root / "data" / dataset_name

    pointcloud_dir = data_dir / "pointclouds"
    volume_dir = data_dir / "volumes"

    split_dir = project_root / "data" / "splits"

    pointcloud_dir.mkdir(parents=True, exist_ok=True)
    volume_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    print("\nGenerating dataset...")
    print("---------------------")

    for class_name, generator in GENERATORS.items():

        print(f"\nClass: {class_name}")

        for i in range(particles_per_class):

            volume, parameters = generator()

            points = volume_to_pointcloud(
                volume,
                num_points=NUM_POINTS
            )

            points = normalize_pointcloud(points)

            points = rotate_pointcloud(points)

            sample_id = f"{class_name}_{i:05d}"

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
                points.astype(np.float32)
            )

            np.save(
                volume_file,
                volume.astype(np.uint8)
            )

            split = assign_split(
                i,
                particles_per_class
            )

            row = {
                "sample_id": sample_id,
                "class": class_name,
                "split": split,
                "pointcloud_file":
                    str(pointcloud_file.relative_to(project_root)),
                "volume_file":
                    str(volume_file.relative_to(project_root)),
                "num_points": NUM_POINTS,
            }

            row.update(parameters)

            rows.append(row)

            if (i + 1) % 100 == 0:
                print(
                    f"Generated {i + 1}/"
                    f"{particles_per_class}"
                )

    # ----------------------------------------------
    # Save master metadata
    # ----------------------------------------------

    metadata_file = data_dir / "metadata.csv"

    all_columns = sorted(
        set().union(*(row.keys() for row in rows))
    )

    with open(
        metadata_file,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=all_columns
        )

        writer.writeheader()
        writer.writerows(rows)


    # Save separate split files
   

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        split_rows = [
            row
            for row in rows
            if row["split"] == split_name
        ]

        split_file = (
            split_dir /
            f"{dataset_name}_{split_name}.csv"
        )

        with open(
            split_file,
            "w",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=all_columns
            )

            writer.writeheader()
            writer.writerows(split_rows)

  
    # Summary


    print("\n==========================")
    print("DATASET COMPLETE")
    print("==========================")

    print("Total particles:", len(rows))

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        count = sum(
            row["split"] == split_name
            for row in rows
        )

        print(
            f"{split_name.capitalize()}:",
            count
        )

    print("\nSaved to:")
    print(data_dir)


if __name__ == "__main__":

    generate_dataset(
        particles_per_class=2000,
        dataset_name="full"
    )