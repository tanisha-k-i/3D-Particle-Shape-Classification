"""Shared labels, metrics, and reproducibility helpers."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ['spherical', 'angular', 'elongated', 'platy']
FEATURES = ['sphericity', 'elongation', 'flatness', 'aspect_ratio_pca']

def metrics(y, pred):
    active = [cls for cls in CLASSES if cls in set(y)]
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=CLASSES, average='macro', zero_division=0)),
                macro_f1_present_classes=float(f1_score(y, pred, labels=active, average='macro', zero_division=0)),
                classification_report=classification_report(y, pred, labels=CLASSES, output_dict=True, zero_division=0),
                confusion_matrix=confusion_matrix(y, pred, labels=CLASSES).tolist(), labels=CLASSES)

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))

def rule_predict(frame, elongation=2., flatness=2., sphericity=.9):
    # Precedence is fixed before evaluation. Rods and plates are separated by PCA ratios.
    return np.select([frame.elongation >= elongation, frame.flatness >= flatness,
                      frame.sphericity >= sphericity], ['elongated', 'platy', 'spherical'], default='angular')
