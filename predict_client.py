"""CLI client for sending real-time diabetes risk predictions to TensorFlow Serving."""

import argparse
import base64
import json
import time
from typing import Any, Dict, List, Tuple

import requests
import tensorflow as tf

DEFAULT_ENDPOINT = "http://localhost:8080/v1/models/diabetes-prediction-model:predict"


def _bytes_feature(value: str) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value.encode("utf-8")]))


def _float_feature(value: float) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[float(value)]))


def _int64_feature(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(value)]))


def serialize_patient_example(record: Dict[str, Any]) -> str:
    """Serialize raw patient clinical attributes into a Base64 tf.train.Example."""
    feature = {
        "gender": _bytes_feature(str(record["gender"])),
        "age": _float_feature(record["age"]),
        "hypertension": _int64_feature(record["hypertension"]),
        "heart_disease": _int64_feature(record["heart_disease"]),
        "smoking_history": _bytes_feature(str(record["smoking_history"])),
        "bmi": _float_feature(record["bmi"]),
        "HbA1c_level": _float_feature(record["HbA1c_level"]),
        "blood_glucose_level": _int64_feature(record["blood_glucose_level"]),
    }
    example = tf.train.Example(features=tf.train.Features(feature=feature))
    return base64.b64encode(example.SerializeToString()).decode("utf-8")


def categorize_risk(probability: float) -> str:
    """Map predicted probability to a clinical risk tier."""
    if probability >= 0.50:
        return "HIGH RISK (Diabetes)"
    if probability >= 0.20:
        return "MODERATE RISK (Pre-diabetes / Follow-up Recommended)"
    return "LOW RISK (Non-Diabetes)"


def predict(
    records: List[Dict[str, Any]], endpoint: str = DEFAULT_ENDPOINT, timeout: int = 15
) -> Tuple[List[float], float]:
    """Send a REST prediction request to TensorFlow Serving and return probabilities + latency."""
    payload = {
        "signature_name": "serving_default",
        "instances": [{"examples": {"b64": serialize_patient_example(r)}} for r in records],
    }
    start = time.perf_counter()
    resp = requests.post(endpoint, json=payload, timeout=timeout)
    latency_ms = (time.perf_counter() - start) * 1000.0
    resp.raise_for_status()
    probs = [float(p[0]) for p in resp.json()["predictions"]]
    return probs, latency_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a patient profile to the Diabetes Risk Prediction TensorFlow Serving API."
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="TF Serving predict URL")
    parser.add_argument("--gender", default="Male", choices=["Female", "Male", "Other"])
    parser.add_argument("--age", type=float, required=True, help="Patient age in years")
    parser.add_argument("--hypertension", type=int, default=0, choices=[0, 1])
    parser.add_argument("--heart-disease", type=int, default=0, choices=[0, 1])
    parser.add_argument(
        "--smoking-history",
        default="never",
        choices=["never", "No Info", "current", "former", "ever", "not current"],
    )
    parser.add_argument("--bmi", type=float, required=True, help="Body Mass Index")
    parser.add_argument("--hba1c", type=float, required=True, help="HbA1c level (%)")
    parser.add_argument("--glucose", type=int, required=True, help="Blood glucose level (mg/dL)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record = {
        "gender": args.gender,
        "age": args.age,
        "hypertension": args.hypertension,
        "heart_disease": args.heart_disease,
        "smoking_history": args.smoking_history,
        "bmi": args.bmi,
        "HbA1c_level": args.hba1c,
        "blood_glucose_level": args.glucose,
    }
    probs, latency_ms = predict([record], endpoint=args.endpoint)
    prob = probs[0]
    output = {
        "input": record,
        "diabetes_probability": round(prob, 4),
        "risk_category": categorize_risk(prob),
        "predicted_label": int(prob >= 0.5),
        "latency_ms": round(latency_ms, 2),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
