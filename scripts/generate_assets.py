#!/usr/bin/env python3
"""Deterministic asset generator for AGNI-SHOLA (Ooty Hacks prototype).

Generates:
  - assets/scenarios/baseline.json
  - assets/scenarios/high_wind.json
  - assets/scenarios/fog_descends.json
  - assets/models/toy_propensity_opset15.onnx

Note: All scenarios and the synthetic propensity model are DEMO-ONLY,
UNCALIBRATED illustrative artifacts intended solely for software prototype
testing — NOT for operational firefighting or real-world wildfire prediction.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = REPO_ROOT / "assets" / "scenarios"
MODELS_DIR = REPO_ROOT / "assets" / "models"


def build_scenarios() -> dict[str, dict[str, Any]]:
    """Return the 3 deterministic scenarios matching core-types ScenarioMeta."""
    return {
        "baseline": {
            "id": "baseline",
            "name": "Baseline",
            "description": (
                "Dry late-winter afternoon across the Nilgiris ridge. "
                "Moderate SW breeze, single ignition near Eucalyptus-Lantana interface."
            ),
            "wind_speed_kmh": 18.0,
            "wind_dir_deg": 225.0,
            "ambient_temp_c": 26.0,
            "rel_humidity": 0.32,
            "ignitions": [[128, 128, 1.0]],
            "fog": {
                "enabled": False,
                "visibility_dropout": 0.0,
                "humidity_spike": 0.0,
                "comms_blackout": False,
                "z_fog_base_m": 1850.0,
                "z_fog_top_m": 2250.0,
                "acoustic_enabled": False,
            },
        },
        "high_wind": {
            "id": "high_wind",
            "name": "High Wind Escarpment",
            "description": (
                "Severe gusting westerly wind driving rapid upslope spread "
                "along the western escarpment with dual ignition fronts."
            ),
            "wind_speed_kmh": 48.0,
            "wind_dir_deg": 260.0,
            "ambient_temp_c": 31.0,
            "rel_humidity": 0.18,
            "ignitions": [[88, 140, 1.0], [116, 178, 0.85]],
            "fog": {
                "enabled": False,
                "visibility_dropout": 0.0,
                "humidity_spike": 0.0,
                "comms_blackout": False,
                "z_fog_base_m": 1900.0,
                "z_fog_top_m": 2300.0,
                "acoustic_enabled": False,
            },
        },
        "fog_descends": {
            "id": "fog_descends",
            "name": "The Fog Descends",
            "description": (
                "Dense orographic mist blankets the upper shola band (1800-2300 m): "
                "optical dropout, elevated moisture, comms blackout, and acoustic crackle triggers."
            ),
            "wind_speed_kmh": 22.0,
            "wind_dir_deg": 240.0,
            "ambient_temp_c": 16.0,
            "rel_humidity": 0.58,
            "ignitions": [[142, 118, 0.95], [164, 152, 0.75]],
            "fog": {
                "enabled": True,
                "visibility_dropout": 0.75,
                "humidity_spike": 0.25,
                "comms_blackout": True,
                "z_fog_base_m": 1800.0,
                "z_fog_top_m": 2300.0,
                "acoustic_enabled": True,
            },
        },
    }


def write_scenarios() -> list[Path]:
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for key, payload in build_scenarios().items():
        path = SCENARIOS_DIR / f"{key}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# Minimal pure-Python ONNX opset-15 protobuf serializer (zero extra deps)
# ---------------------------------------------------------------------------

def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _tag(field_number: int, wire_type: int) -> bytes:
    return _varint((field_number << 3) | wire_type)


def _field_varint(field_number: int, val: int) -> bytes:
    return _tag(field_number, 0) + _varint(val)


def _field_bytes(field_number: int, data: bytes) -> bytes:
    return _tag(field_number, 2) + _varint(len(data)) + data


def _field_str(field_number: int, text: str) -> bytes:
    return _field_bytes(field_number, text.encode("utf-8"))


def _tensor_proto_f32(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    parts = [
        *(_field_varint(1, int(d)) for d in arr_f32.shape),
        _field_varint(2, 1),  # FLOAT = 1
        _field_str(8, name),
        _field_bytes(9, arr_f32.tobytes()),
    ]
    return b"".join(parts)


def _value_info_f32(name: str, dims: list[int | str]) -> bytes:
    dim_bytes = bytearray()
    for d in dims:
        if isinstance(d, int):
            dim_bytes += _field_bytes(1, _field_varint(1, d))
        else:
            dim_bytes += _field_bytes(1, _field_str(2, d))
    tensor_type = _field_varint(1, 1) + _field_bytes(2, bytes(dim_bytes))
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _node_proto(op_type: str, inputs: list[str], outputs: list[str], name: str) -> bytes:
    parts = [
        *(_field_str(1, inp) for inp in inputs),
        *(_field_str(2, out) for out in outputs),
        _field_str(3, name),
        _field_str(4, op_type),
    ]
    return b"".join(parts)


def _export_mlp_onnx_opset15_manual(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    out_path: Path,
) -> None:
    """Serialize a 2-layer ReLU MLP with [0, 1] Clip output as ONNX opset 15."""
    clip_min = np.array(0.0, dtype=np.float32)
    clip_max = np.array(1.0, dtype=np.float32)

    initializers = [
        _tensor_proto_f32("W1", w1),
        _tensor_proto_f32("B1", b1),
        _tensor_proto_f32("W2", w2),
        _tensor_proto_f32("B2", b2),
        _tensor_proto_f32("clip_min", clip_min),
        _tensor_proto_f32("clip_max", clip_max),
    ]

    nodes = [
        _node_proto("MatMul", ["input", "W1"], ["mm1"], "MatMul_1"),
        _node_proto("Add", ["mm1", "B1"], ["add1"], "Add_1"),
        _node_proto("Relu", ["add1"], ["relu1"], "Relu_1"),
        _node_proto("MatMul", ["relu1", "W2"], ["mm2"], "MatMul_2"),
        _node_proto("Add", ["mm2", "B2"], ["add2"], "Add_2"),
        _node_proto("Clip", ["add2", "clip_min", "clip_max"], ["output"], "Clip_out"),
    ]

    graph = b"".join(
        [
            *(_field_bytes(1, n) for n in nodes),
            _field_str(2, "agni_shola_toy_propensity"),
            *(_field_bytes(5, init) for init in initializers),
            _field_bytes(11, _value_info_f32("input", ["batch", 8])),
            _field_bytes(12, _value_info_f32("output", ["batch", 1])),
        ]
    )

    opset_import = _field_str(1, "") + _field_varint(2, 15)
    model = b"".join(
        [
            _field_varint(1, 8),  # ir_version = 8 (standard for opset 15)
            _field_str(2, "agni-shola-generate-assets"),  # producer_name
            _field_str(3, "0.1.0"),  # producer_version
            _field_varint(5, 1),  # model_version
            _field_str(
                6,
                "Demo-only uncalibrated synthetic wildfire propensity MLP (opset 15).",
            ),  # doc_string
            _field_bytes(7, graph),  # graph
            _field_bytes(8, opset_import),  # opset_import
        ]
    )
    out_path.write_bytes(model)


def _generate_synthetic_dataset(seed: int = 42, n_samples: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic training data matching the exact 8 clamped features.

    Feature order (must match crates/ai-engine):
      0: elevation_m / 2600.0      in [0, 1]
      1: slope_rad / 1.0           in [0, 1]
      2: cos(aspect_rad)           in [-1, 1]
      3: fuel_flammability_code    in [0, 1]
      4: (temp_c - 5.0) / 35.0     in [0, 1]
      5: rel_humidity              in [0, 1]
      6: dist_road_m / 2000.0      in [0, 1]
      7: dist_settlement_m / 2000.0 in [0, 1]
    """
    rng = np.random.default_rng(seed)
    elev = rng.uniform(0.35, 1.0, size=n_samples)
    slope = rng.uniform(0.0, 0.9, size=n_samples)
    aspect_cos = rng.uniform(-1.0, 1.0, size=n_samples)
    fuel_code = rng.choice(
        [0.0, 0.05, 0.10, 0.25, 0.55, 0.70, 0.85, 0.95],
        size=n_samples,
    )
    temp_norm = rng.uniform(0.2, 0.95, size=n_samples)
    humidity = rng.uniform(0.1, 0.95, size=n_samples)
    dist_road = rng.uniform(0.0, 1.0, size=n_samples)
    dist_settle = rng.uniform(0.0, 1.0, size=n_samples)

    X = np.stack(
        [elev, slope, aspect_cos, fuel_code, temp_norm, humidity, dist_road, dist_settle],
        axis=1,
    ).astype(np.float32)

    # Illustrative synthetic target score in [0, 1]
    raw = (
        0.42 * fuel_code
        + 0.22 * temp_norm
        + 0.20 * slope
        + 0.12 * np.exp(-2.5 * dist_road)
        + 0.08 * np.exp(-2.0 * dist_settle)
        + 0.05 * (0.5 * (aspect_cos + 1.0))
        - 0.30 * humidity
        - 0.05 * elev
        + 0.18
    )
    noise = rng.normal(0.0, 0.015, size=n_samples)
    y = np.clip(raw + noise, 0.0, 1.0).astype(np.float32)
    return X, y


def train_and_export_model() -> tuple[Path | None, str]:
    """Train tiny MLPRegressor(16,) and export ONNX opset 15."""
    try:
        from sklearn.neural_network import MLPRegressor
    except ImportError:
        return None, "scikit-learn not installed"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "toy_propensity_opset15.onnx"

    X, y = _generate_synthetic_dataset(seed=42, n_samples=8192)
    mlp = MLPRegressor(
        hidden_layer_sizes=(16,),
        activation="relu",
        max_iter=200,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=10,
    )
    mlp.fit(X, y)

    # Prefer skl2onnx if installed, otherwise use pure-Python opset-15 exporter.
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        initial_type = [("input", FloatTensorType([None, 8]))]
        onx = convert_sklearn(mlp, initial_types=initial_type, target_opset=15)
        out_path.write_bytes(onx.SerializeToString())
        method = "skl2onnx"
    except ImportError:
        w1 = mlp.coefs_[0].astype(np.float32)
        b1 = mlp.intercepts_[0].astype(np.float32)
        w2 = mlp.coefs_[1].astype(np.float32)
        b2 = mlp.intercepts_[1].astype(np.float32)
        _export_mlp_onnx_opset15_manual(w1, b1, w2, b2, out_path)
        method = "pure-python-opset15-protobuf"

    # Verify with onnxruntime if installed
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        # Small parity check against sklearn (clipped to [0, 1])
        X_sample = X[:16]
        expected = np.clip(mlp.predict(X_sample), 0.0, 1.0).astype(np.float32).reshape(-1, 1)
        got = sess.run([out_name], {inp_name: X_sample})[0]
        max_diff = float(np.max(np.abs(expected - got)))
        assert got.shape == (16, 1), f"Unexpected shape: {got.shape}"
        assert np.all(np.isfinite(got)), "Non-finite output on sample batch"
        assert max_diff < 1e-4, f"Parity mismatch vs sklearn: max_diff={max_diff}"

        # Full 256x256 = 65536 batch shape & finiteness check
        rng = np.random.default_rng(123)
        X_full = rng.uniform(0.0, 1.0, size=(65536, 8)).astype(np.float32)
        X_full[:, 2] = rng.uniform(-1.0, 1.0, size=65536).astype(np.float32)
        got_full = sess.run([out_name], {inp_name: X_full})[0]
        assert got_full.shape == (65536, 1), f"Unexpected full shape: {got_full.shape}"
        assert np.all(np.isfinite(got_full)), "Non-finite output on 65536 batch"
        assert float(got_full.min()) >= 0.0 and float(got_full.max()) <= 1.0

        detail = (
            f"method={method}, ort={ort.__version__}, parity_max_diff={max_diff:.2e}, "
            f"full_batch=[65536,8]->{list(got_full.shape)} "
            f"min={float(got_full.min()):.4f} max={float(got_full.max()):.4f}"
        )
    except ImportError:
        detail = f"method={method}, onnxruntime not available for verification"

    return out_path, detail


def main() -> int:
    scenario_paths = write_scenarios()
    for p in scenario_paths:
        # Round-trip JSON validation
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "id" in data and "fog" in data and "ignitions" in data
        print(f"SCENARIO OK: {p} ({p.stat().st_size} bytes)")

    model_path, model_info = train_and_export_model()
    if model_path is not None:
        print(f"MODEL OK:    {model_path} ({model_path.stat().st_size} bytes) | {model_info}")
    else:
        print(f"MODEL SKIP:  {model_info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
