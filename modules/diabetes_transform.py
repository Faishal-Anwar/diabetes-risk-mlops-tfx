"""TensorFlow Transform preprocessing module for Diabetes Risk Prediction."""

import os
import sys

import tensorflow as tf
import tensorflow_transform as tft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diabetes_constants import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    LABEL_KEY,
    NUMERICAL_FEATURES,
    transformed_name,
)


def _to_dense_1d(x, default_value):
    """Convert a SparseTensor or 2D dense Tensor into a flat 1D dense Tensor."""
    if isinstance(x, tf.sparse.SparseTensor):
        x = tf.sparse.to_dense(
            tf.SparseTensor(x.indices, x.values, [x.dense_shape[0], 1]),
            default_value,
        )
    return tf.reshape(x, [-1])


def _convert_num_to_one_hot(label_tensor: tf.Tensor, num_labels: int) -> tf.Tensor:
    """Convert integer vocabulary indices into a dense one-hot encoded matrix."""
    one_hot_tensor = tf.one_hot(label_tensor, num_labels)
    return tf.reshape(one_hot_tensor, [-1, num_labels])


def preprocessing_fn(inputs):
    """TFX Transform callback that preprocesses raw clinical features.

    Args:
        inputs: Dictionary mapping raw feature keys to input Tensors.

    Returns:
        Dictionary mapping transformed feature keys to preprocessed Tensors.
    """
    outputs = {}

    # One-hot encode categorical features with 1 OOV bucket for unseen values
    for key, dim in CATEGORICAL_FEATURES.items():
        int_value = tft.compute_and_apply_vocabulary(
            _to_dense_1d(inputs[key], ""),
            top_k=dim,
            num_oov_buckets=1,
        )
        outputs[transformed_name(key)] = _convert_num_to_one_hot(
            int_value, num_labels=dim + 1
        )

    # Standardize continuous clinical measurements via z-score normalization
    for key in NUMERICAL_FEATURES:
        scaled = tft.scale_to_z_score(
            tf.cast(_to_dense_1d(inputs[key], 0.0), tf.float32)
        )
        outputs[transformed_name(key)] = tf.reshape(scaled, [-1, 1])

    # Cast binary clinical indicators (0/1) to float32 column vectors
    for key in BINARY_FEATURES:
        binary_val = tf.cast(_to_dense_1d(inputs[key], 0), tf.float32)
        outputs[transformed_name(key)] = tf.reshape(binary_val, [-1, 1])

    # Keep label as 1D int64 tensor for binary classification
    outputs[transformed_name(LABEL_KEY)] = tf.cast(
        _to_dense_1d(inputs[LABEL_KEY], 0), tf.int64
    )

    return outputs
