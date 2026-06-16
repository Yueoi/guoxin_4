from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_model_bundle(bundle: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    if path.suffix.lower() not in {".joblib", ".pkl"}:
        path = path.with_suffix(".joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(bundle)
    payload.setdefault("format", "emg_gesture_model_bundle")
    payload.setdefault("format_version", 1)
    joblib.dump(payload, path)
    return path


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(Path(path))
    if "format" not in bundle:
        bundle["format"] = "emg_gesture_model_bundle"
    if "format_version" not in bundle:
        bundle["format_version"] = 1
    return bundle
