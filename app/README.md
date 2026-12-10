# Streamlit inference demo

`streamlit_app.py` is the original demo, moved from the project root. Only the
project-root path was adjusted (`ROOT` is now the parent of `app/`); the model
loading and prediction code is unchanged.

```bash
streamlit run app/streamlit_app.py
```

The app:

- lists deep checkpoints in `models/*.pt` that also have completed
  `results/<run>/training_complete.json` and `metrics.json` files;
- shows saved test and boundary accuracy for the selected checkpoint;
- predicts a built-in labeled particle or an uploaded STL/OBJ/PLY mesh,
  `(N, 3)` `.npy` point cloud, or CSV with `x, y, z` columns;
- displays the predicted class, softmax score, a 3D view, and the test
  confusion matrix.

Built-in examples need the assembled point clouds under `data/full/` or
`data/boundary/`. Uploaded examples work without them. A confidence score for
one upload is not an accuracy measurement. See
`results/sensitivity_analysis/README.md` for the demonstration notes.
