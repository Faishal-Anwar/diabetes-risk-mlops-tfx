"""TFX Tuner module using KerasTuner for Diabetes Risk Prediction."""

import os
import sys
from typing import Any, Dict, NamedTuple, Text

import keras_tuner as kt
import tensorflow as tf
import tensorflow_transform as tft
from keras_tuner.engine import base_tuner
from tfx.components.trainer.fn_args_utils import FnArgs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diabetes_constants import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    LABEL_KEY,
    NUMERICAL_FEATURES,
    transformed_name,
)

TunerFnResult = NamedTuple(
    "TunerFnResult",
    [
        ("tuner", base_tuner.BaseTuner),
        ("fit_kwargs", Dict[Text, Any]),
    ],
)

BATCH_SIZE = 256
NUM_EPOCHS = 10


def _gzip_reader_fn(filenames):
    """Load GZIP-compressed TFRecord files."""
    return tf.data.TFRecordDataset(filenames, compression_type="GZIP")


def _input_fn(
    file_pattern,
    tf_transform_output: tft.TFTransformOutput,
    num_epochs: int = None,
    batch_size: int = BATCH_SIZE,
) -> tf.data.Dataset:
    """Create a batched tf.data.Dataset from transformed TFRecord examples."""
    transformed_feature_spec = (
        tf_transform_output.transformed_feature_spec().copy()
    )

    dataset = tf.data.experimental.make_batched_features_dataset(
        file_pattern=file_pattern,
        batch_size=batch_size,
        features=transformed_feature_spec,
        reader=_gzip_reader_fn,
        num_epochs=num_epochs,
        label_key=transformed_name(LABEL_KEY),
    )
    return dataset


def _build_model(hp: kt.HyperParameters) -> tf.keras.Model:
    """Build a tunable Tabular MLP model for diabetes risk prediction."""
    input_features = []

    for key, dim in CATEGORICAL_FEATURES.items():
        input_features.append(
            tf.keras.Input(shape=(dim + 1,), name=transformed_name(key))
        )

    for key in NUMERICAL_FEATURES:
        input_features.append(
            tf.keras.Input(shape=(1,), name=transformed_name(key))
        )

    for key in BINARY_FEATURES:
        input_features.append(
            tf.keras.Input(shape=(1,), name=transformed_name(key))
        )

    x = tf.keras.layers.concatenate(input_features)

    num_layers = hp.Int("num_layers", min_value=2, max_value=4, step=1)
    dense_units = hp.Int("dense_units", min_value=32, max_value=128, step=32)
    dropout_rate = hp.Float("dropout_rate", min_value=0.1, max_value=0.3, step=0.1)
    learning_rate = hp.Choice("learning_rate", values=[1e-2, 1e-3, 5e-4])

    for i in range(num_layers):
        units = max(16, dense_units // (2**i)) if i > 0 else dense_units
        x = tf.keras.layers.Dense(units, activation="relu", name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.Dropout(dropout_rate, name=f"dropout_{i}")(x)

    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    model = tf.keras.Model(inputs=input_features, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def tuner_fn(fn_args: FnArgs) -> TunerFnResult:
    """TFX Tuner entry point returning a KerasTuner instance and fit arguments."""
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_graph_path)

    train_set = _input_fn(
        fn_args.train_files, tf_transform_output, num_epochs=None
    )
    eval_set = _input_fn(
        fn_args.eval_files, tf_transform_output, num_epochs=None
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
    )

    tuner = kt.RandomSearch(
        hypermodel=_build_model,
        objective=kt.Objective("val_auc", direction="max"),
        max_trials=6,
        executions_per_trial=1,
        directory=fn_args.working_dir,
        project_name="diabetes_kt_tuning",
        seed=42,
    )

    return TunerFnResult(
        tuner=tuner,
        fit_kwargs={
            "x": train_set,
            "validation_data": eval_set,
            "steps_per_epoch": fn_args.train_steps,
            "validation_steps": fn_args.eval_steps,
            "epochs": NUM_EPOCHS,
            "callbacks": [early_stopping],
        },
    )
