"""Local, beginner-friendly particle shape demo. Run with streamlit run app.py."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from app_inference import load_model, predict, points_from_mesh  # noqa: E402


st.set_page_config(page_title="3D Particle Shape Classifier", page_icon="🔬", layout="wide")
st.title("3D Particle Shape Classifier")
st.write("Try a particle, see the prediction, and check how the model performed on labeled data.")


@st.cache_resource
def cached_model(path):
    return load_model(path)


def available_models():
    choices = {}
    for checkpoint in sorted((ROOT / "models").glob("*.pt")):
        run = checkpoint.stem
        folder = ROOT / "results" / run
        if (folder / "training_complete.json").exists() and (folder / "metrics.json").exists() and not run.startswith("smoke"):
            choices[run] = checkpoint
    return choices


choices = available_models()
if not choices:
    st.error("No fully trained and evaluated model is available yet.")
    st.stop()

def display_model(name):
    label = name.replace("pointnetpp", "PointNet++").replace("pointnet", "PointNet")
    label = label.replace("_2048", " (2,048 points)").replace("_1024", " (1,024 points)").replace("_512", " (512 points)")
    return label.replace("_no_rotation", ", without extra rotations").replace("_rotation", "").replace("_grouped", ", grouped split")


run = st.selectbox("Model", list(choices), format_func=display_model)
model, config = cached_model(str(choices[run]))
metrics = json.loads((ROOT / "results" / run / "metrics.json").read_text())

st.subheader("How accurate was it on labeled data?")
a, b, c = st.columns(3)
a.metric("Test accuracy", f"{metrics['clean_test']['accuracy']:.1%}")
b.metric("Boundary set accuracy", f"{metrics['boundary']['accuracy']:.1%}")
c.metric("Test examples", sum(sum(row) for row in metrics['clean_test']['confusion_matrix']))
st.caption("Accuracy means correct predictions divided by all labeled examples. The boundary set contains only elongated and platy shapes. These scores describe this synthetic dataset; they do not guarantee accuracy on a new real-world particle.")
if not run.endswith("grouped"):
    st.info("The original test set repeats many training geometries. Its score can overstate performance on truly new shapes. Select a grouped model when one has finished evaluation.")

st.subheader("Try a particle")
source = st.radio("Choose an input", ["Built-in labeled example", "Upload my point cloud"], horizontal=True)
true_label = None
points = None
if source == "Built-in labeled example":
    cohort = st.selectbox("Example set", ["clean_test", "boundary"], format_func=lambda value: "Test set" if value == "clean_test" else "Boundary set")
    predictions_file = ROOT / "results" / run / f"{cohort}_predictions.csv"
    examples = pd.read_csv(predictions_file)
    errors_only = st.checkbox("Show only examples this model got wrong")
    if errors_only:
        examples = examples[examples["deep_prediction"] != examples["class"]]
    if examples.empty:
        st.success("No examples match this filter.")
        st.stop()
    selected = st.selectbox("Particle", examples.index.tolist(), format_func=lambda index: f"{examples.loc[index, 'sample_id']} — actual: {examples.loc[index, 'class']}")
    row = examples.loc[selected]
    true_label = row["class"]
    points = np.load(ROOT / row["pointcloud_file"], allow_pickle=False)
else:
    st.caption("Upload a 3D mesh (STL, OBJ, PLY), an (N, 3) NumPy point cloud, or a CSV with x, y, z columns. At least 32 surface points are needed.")
    upload = st.file_uploader("3D particle file", type=["stl", "obj", "ply", "npy", "csv"])
    if upload is not None:
        try:
            if upload.name.lower().endswith(".npy"):
                points = np.load(io.BytesIO(upload.getvalue()), allow_pickle=False)
            elif upload.name.lower().endswith(".csv"):
                frame = pd.read_csv(io.BytesIO(upload.getvalue()))
                points = frame[["x", "y", "z"]].to_numpy() if {"x", "y", "z"}.issubset(frame.columns) else frame.to_numpy()
            else:
                points = points_from_mesh(upload.getvalue(), upload.name.rsplit(".", 1)[-1], int(config["points"]))
        except (ValueError, KeyError, OSError, pd.errors.ParserError) as error:
            st.error(f"Could not read this point cloud: {error}")
    known_label = st.selectbox("Known shape (optional)", ["Unknown", "spherical", "angular", "elongated", "platy"])
    if known_label != "Unknown":
        true_label = known_label

if points is not None:
    try:
        label, scores, prepared = predict(model, points, int(config["points"]))
    except (ValueError, TypeError) as error:
        st.error(str(error))
        st.stop()
    left, right = st.columns([1, 2])
    with left:
        st.metric("Predicted shape", label.title())
        st.write(f"Model confidence: **{scores[label]:.1%}**")
        if true_label:
            (st.success if label == true_label else st.error)(f"Actual shape: {true_label.title()} — {'correct' if label == true_label else 'incorrect'}")
        st.caption("Confidence is the model's score for this prediction. It is not a measured accuracy rate.")
        st.bar_chart(pd.Series(scores, name="Model score"))
    with right:
        figure = plt.figure(figsize=(5, 5))
        axis = figure.add_subplot(111, projection="3d")
        axis.scatter(*prepared[::max(1, len(prepared) // 1000)].T, s=2, alpha=.65)
        axis.set(xlabel="x", ylabel="y", zlabel="z")
        axis.set_box_aspect((1, 1, 1))
        st.pyplot(figure)
        plt.close(figure)
        st.caption("3D view of the sampled particle surface.")

with st.expander("See the full test results"):
    st.write("Rows are actual shapes; columns are predicted shapes.")
    labels = metrics["clean_test"]["labels"]
    st.dataframe(pd.DataFrame(metrics["clean_test"]["confusion_matrix"], index=labels, columns=labels))
    st.write(f"Macro F1: {metrics['clean_test']['macro_f1']:.3f}")
