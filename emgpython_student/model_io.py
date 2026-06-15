from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


MODEL_FORMAT = "emg_gesture_model_bundle"
MODEL_FORMAT_VERSION = 1


def save_model_bundle(bundle: dict[str, Any], output_path: str | Path) -> Path:
    """Save a trained model bundle, including metadata required for inference."""
    output = Path(output_path)
    if output.suffix.lower() not in {".pkl", ".pickle"}:
        output = output.with_suffix(".pkl")
    output.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(bundle)
    payload.setdefault("format", MODEL_FORMAT)
    payload.setdefault("format_version", MODEL_FORMAT_VERSION)

    with output.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return output


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load a trained model bundle from disk."""
    source = Path(path)
    with source.open("rb") as fh:
        bundle = pickle.load(fh)

    if not isinstance(bundle, dict):
        raise ValueError("model bundle must be a dict")
    if bundle.get("format") != MODEL_FORMAT:
        raise ValueError(f"unsupported model format: {bundle.get('format')!r}")
    return bundle
