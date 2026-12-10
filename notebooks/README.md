# Notebooks

No Jupyter notebooks were included in the original project, so none are
invented here. The training, evaluation, and analysis code lives in `src/`:

- `src/generate_dataset.py`, `src/generate_boundary_dataset.py` — data generation
- `src/extract_descriptors.py`, `src/geometry_split.py` — preprocessing/splits
- `src/classical_experiments.py` — rules and Random Forest
- `src/train_deep.py`, `src/run_experiments.py` — PointNet/PointNet++ training
- `src/evaluate_deep.py`, `src/sensitivity_analysis.py`, `src/build_report.py` — evaluation and reporting

Saved experiment outputs are in `results/`.
