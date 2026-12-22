"""Constants for the Diabetes Risk Prediction TFX pipeline."""

# Categorical string features and their expected vocabulary sizes
CATEGORICAL_FEATURES = {
    "gender": 3,
    "smoking_history": 6,
}

# Continuous numerical features to be standardized with z-score scaling
NUMERICAL_FEATURES = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]

# Binary medical history indicator features (0 or 1)
BINARY_FEATURES = [
    "hypertension",
    "heart_disease",
]

# Target label column
LABEL_KEY = "diabetes"


def transformed_name(key: str) -> str:
    """Return the transformed feature name suffix used by TensorFlow Transform."""
    return f"{key}_xf"
