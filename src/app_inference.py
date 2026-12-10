"""Input validation and inference shared by the Streamlit demo."""
from pathlib import Path
import io
import numpy as np
import torch
import trimesh

from experiment_common import CLASSES
from pointnet_models import build_model


def prepare_points(points, count=2048):
    """Convert a surface point cloud to the model's centred, unit-radius input."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 32:
        raise ValueError("Provide at least 32 points with exactly three columns: x, y, z.")
    if not np.isfinite(points).all():
        raise ValueError("Point coordinates must all be finite numbers.")
    points = points - points.mean(axis=0, keepdims=True)
    radius = np.linalg.norm(points, axis=1).max()
    if radius <= 0:
        raise ValueError("The points must describe a shape, not one repeated location.")
    points = points / radius
    if len(points) != count:
        rng = np.random.default_rng(1729)
        indices = rng.choice(len(points), count, replace=len(points) < count)
        points = points[indices]
    return np.ascontiguousarray(points, dtype=np.float32)


def load_model(checkpoint_path):
    torch.set_num_threads(4)
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def predict(model, points, count=2048):
    prepared = prepare_points(points, count)
    with torch.inference_mode():
        logits, _, _ = model(torch.from_numpy(prepared)[None])
        scores = torch.softmax(logits[0], dim=0).numpy()
    return CLASSES[int(scores.argmax())], dict(zip(CLASSES, scores.tolist())), prepared


def points_from_mesh(data, extension, count=2048):
    """Read a 3D mesh or PLY point set and sample its surface."""
    shape = trimesh.load(io.BytesIO(data), file_type=extension.lower().lstrip('.'))
    if isinstance(shape, trimesh.Scene):
        shape = shape.to_mesh()
    if isinstance(shape, trimesh.Trimesh) and len(shape.faces):
        return shape.sample(count)
    if hasattr(shape, 'vertices'):
        return np.asarray(shape.vertices)
    raise ValueError("This 3D file has no usable surface points.")
