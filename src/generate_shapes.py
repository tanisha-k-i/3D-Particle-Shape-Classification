import numpy as np
from pointcloud import volume_to_pointcloud, normalize_pointcloud


SIZE = 64


def create_sphere(size=SIZE, radius=18):
    center = size // 2

    z, y, x = np.indices((size, size, size))

    particle = (
        (x - center) ** 2
        + (y - center) ** 2
        + (z - center) ** 2
        <= radius ** 2
    )

    return particle


def create_ellipsoid(size=SIZE, rx=20, ry=10, rz=10):
    center = size // 2

    z, y, x = np.indices((size, size, size))

    particle = (
        ((x - center) / rx) ** 2
        + ((y - center) / ry) ** 2
        + ((z - center) / rz) ** 2
        <= 1
    )

    return particle


def create_platy(size=SIZE, rx=20, ry=20, rz=6):
    return create_ellipsoid(
        size=size,
        rx=rx,
        ry=ry,
        rz=rz
    )


def create_blocky(size=SIZE, rx=16, ry=16, rz=16, exponent=4):
    center = size // 2

    z, y, x = np.indices((size, size, size))

    particle = (
        (np.abs(x - center) / rx) ** exponent
        + (np.abs(y - center) / ry) ** exponent
        + (np.abs(z - center) / rz) ** exponent
        <= 1
    )

    return particle


def show_particles(particles):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))

    for ax, (name, particle) in zip(axes.flat, particles.items()):
        middle = particle.shape[2] // 2

        ax.imshow(
            particle[:, :, middle],
            cmap="gray"
        )

        ax.set_title(name)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    particles = {
        "Spherical": create_sphere(),

        "Elongated": create_ellipsoid(
            rx=24,
            ry=9,
            rz=9
        ),

        "Platy": create_platy(
            rx=21,
            ry=21,
            rz=6
        ),

        "Angular / Blocky": create_blocky()
    }
    sphere = particles["Spherical"]

    points = volume_to_pointcloud(
        sphere,
        num_points=2048
    )

    points = normalize_pointcloud(points)

    print("\n--- POINT CLOUD TEST ---")
    print("Point cloud shape:", points.shape)
    print("First 5 points:")
    print(points[:5])

    print(
        "Maximum distance from centre:",
        np.linalg.norm(points, axis=1).max()
    )

    for name, particle in particles.items():
        print(
             name,
            "| shape:",
            particle.shape,
            "| voxels:",
            particle.sum()
        )

    show_particles(particles)
