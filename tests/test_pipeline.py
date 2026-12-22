"""Unit and integration tests for the Diabetes Risk Prediction MLOps pipeline."""

import base64
import os
import sys

import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "modules"))

from diabetes_constants import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    LABEL_KEY,
    NUMERICAL_FEATURES,
    transformed_name,
)
from predict_client import categorize_risk, serialize_patient_example


def _latest_saved_model_dir() -> str:
    serving_dir = os.path.join(PROJECT_ROOT, "serving_model_dir")
    versions = sorted(
        d for d in os.listdir(serving_dir) if os.path.isdir(os.path.join(serving_dir, d))
    )
    assert len(versions) >= 1, "No exported SavedModel version found in serving_model_dir/"
    return os.path.join(serving_dir, versions[-1])


def test_feature_constants_and_transformed_names():
    assert set(CATEGORICAL_FEATURES.keys()) == {"gender", "smoking_history"}
    assert set(NUMERICAL_FEATURES) == {"age", "bmi", "HbA1c_level", "blood_glucose_level"}
    assert set(BINARY_FEATURES) == {"hypertension", "heart_disease"}
    assert transformed_name("age") == "age_xf"
    assert transformed_name(LABEL_KEY) == "diabetes_xf"


def test_serialize_patient_example_roundtrip():
    patient = {
        "gender": "Female",
        "age": 45.0,
        "hypertension": 1,
        "heart_disease": 0,
        "smoking_history": "never",
        "bmi": 28.4,
        "HbA1c_level": 6.5,
        "blood_glucose_level": 180,
    }
    b64_payload = serialize_patient_example(patient)
    raw_bytes = base64.b64decode(b64_payload)

    parsed = tf.train.Example()
    parsed.ParseFromString(raw_bytes)
    feat = parsed.features.feature

    assert feat["gender"].bytes_list.value[0].decode("utf-8") == "Female"
    assert abs(feat["age"].float_list.value[0] - 45.0) < 1e-5
    assert feat["hypertension"].int64_list.value[0] == 1
    assert feat["blood_glucose_level"].int64_list.value[0] == 180


def test_categorize_risk_tiers():
    assert "HIGH" in categorize_risk(0.85)
    assert "MODERATE" in categorize_risk(0.30)
    assert "LOW" in categorize_risk(0.05)


def test_exported_saved_model_inference_and_tft_graph():
    """Verify the pushed SavedModel parses raw tf.train.Example inputs via embedded TFT graph."""
    model_dir = _latest_saved_model_dir()
    assert os.path.isfile(os.path.join(model_dir, "saved_model.pb"))

    loaded = tf.saved_model.load(model_dir)
    infer = loaded.signatures["serving_default"]

    low_risk = {
        "gender": "Female",
        "age": 26.0,
        "hypertension": 0,
        "heart_disease": 0,
        "smoking_history": "never",
        "bmi": 21.8,
        "HbA1c_level": 4.8,
        "blood_glucose_level": 92,
    }
    high_risk = {
        "gender": "Male",
        "age": 67.0,
        "hypertension": 1,
        "heart_disease": 1,
        "smoking_history": "current",
        "bmi": 34.2,
        "HbA1c_level": 8.2,
        "blood_glucose_level": 240,
    }

    raw_examples = tf.constant(
        [
            base64.b64decode(serialize_patient_example(low_risk)),
            base64.b64decode(serialize_patient_example(high_risk)),
        ],
        dtype=tf.string,
    )
    outputs = infer(examples=raw_examples)
    probs = outputs["output_0"].numpy().flatten()

    assert probs.shape == (2,)
    assert 0.0 <= probs[0] < 0.20, f"Expected low risk probability, got {probs[0]}"
    assert 0.80 < probs[1] <= 1.0, f"Expected high risk probability, got {probs[1]}"


def test_docker_and_monitoring_assets_exist():
    assert os.path.isfile(os.path.join(PROJECT_ROOT, "Dockerfile"))
    assert os.path.isfile(os.path.join(PROJECT_ROOT, "docker-compose.yml"))
    assert os.path.isfile(os.path.join(PROJECT_ROOT, "config", "prometheus.config"))
    assert os.path.isfile(os.path.join(PROJECT_ROOT, "config", "prometheus_scrape.yml"))
