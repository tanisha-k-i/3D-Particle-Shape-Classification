import numpy as np
import trimesh

from skimage.measure import marching_cubes


def volume_to_pointcloud(volume, num_points=2048):
    """
    Convert a 3D binary particle volume into
    a surface point cloud.

    Parameters
    ----------
    volume : numpy array
        3D binary array, e.g. shape (64, 64, 64)

    num_points : int
        Number of surface points to sample.

    Returns
    -------
    points : numpy array
        Shape: (num_points, 3)
    """

    # Step 1:
    # Extract a triangular surface from the voxel volume.
    vertices, faces, _, _ = marching_cubes(
        volume.astype(np.float32),
        level=0.5
    )

    # Step 2:
    # Convert vertices + faces into a mesh object.
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False
    )

    # Step 3:
    # Randomly sample points from the particle surface.
    points, _ = trimesh.sample.sample_surface(
        mesh,
        num_points
    )

    # Convert to float32 to save memory.
    points = points.astype(np.float32)

    return points


def normalize_pointcloud(points):
    """
    Centre point cloud at origin and scale
    it inside a unit sphere.
    """

    # Find centre of particle
    centroid = points.mean(axis=0)

    # Shift centre to (0, 0, 0)
    points = points - centroid

    # Distance of every point from centre
    distances = np.linalg.norm(points, axis=1)

    # Furthest point
    max_distance = distances.max()

    # Scale particle
    points = points / max_distance

    return points.astype(np.float32)