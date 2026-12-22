"""TFX Trainer module for Diabetes Risk Prediction."""

import os
import sys

import tensorflow as tf
import tensorflow_transform as tft
from tfx.components.trainer.fn_args_utils import FnArgs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diabetes_constants import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    LABEL_KEY,
    NUMERICAL_FEATURES,
    transformed_name,
)

BATCH_SIZE = 256
NUM_EPOCHS = 20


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


def _get_serve_tf_examples_fn(model, tf_transform_output: tft.TFTransformOutput):
    """Return a serving function that parses raw tf.train.Example protos."""
    model.tft_layer = tf_transform_output.transform_features_layer()

    @tf.function
    def serve_tf_examples_fn(serialized_tf_examples):
        feature_spec = tf_transform_output.raw_feature_spec()
        feature_spec.pop(LABEL_KEY)
        parsed_features = tf.io.parse_example(serialized_tf_examples, feature_spec)
        transformed_features = model.tft_layer(parsed_features)
        return model(transformed_features)

    return serve_tf_examples_fn


def _build_model(hp: dict) -> tf.keras.Model:
    """Build the Diabetes Risk Prediction neural network using tuned hyperparameters."""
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

    num_layers = int(hp.get("num_layers", 3))
    dense_units = int(hp.get("dense_units", 64))
    dropout_rate = float(hp.get("dropout_rate", 0.2))
    learning_rate = float(hp.get("learning_rate", 1e-3))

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
    model.summary()
    return model


def run_fn(fn_args: FnArgs):
    """TFX Trainer entry point: trains and exports the SavedModel with TFT graph."""
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_output)

    train_dataset = _input_fn(
        fn_args.train_files, tf_transform_output, num_epochs=None
    )
    eval_dataset = _input_fn(
        fn_args.eval_files, tf_transform_output, num_epochs=None
    )

    # Extract best hyperparameters from TFX Tuner output if available
    hp = {}
    if fn_args.hyperparameters:
        hp = fn_args.hyperparameters.get("values", {})

    model = _build_model(hp)

    log_dir = os.path.join(os.path.dirname(fn_args.serving_model_dir), "logs")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=log_dir, update_freq="epoch"
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=4,
        restore_best_weights=True,
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
    )

    model.fit(
        train_dataset,
        steps_per_epoch=fn_args.train_steps,
        validation_data=eval_dataset,
        validation_steps=fn_args.eval_steps,
        epochs=NUM_EPOCHS,
        callbacks=[tensorboard_callback, early_stopping, reduce_lr],
    )

    signatures = {
        "serving_default": _get_serve_tf_examples_fn(
            model, tf_transform_output
        ).get_concrete_function(
            tf.TensorSpec(shape=[None], dtype=tf.string, name="examples")
        )
    }

    model.save(
        fn_args.serving_model_dir,
        save_format="tf",
        signatures=signatures,
    )

    # Save model architecture diagram if pydot/graphviz is available
    try:
        plot_path = os.path.join(
            os.path.dirname(fn_args.serving_model_dir), "model_architecture.png"
        )
        tf.keras.utils.plot_model(
            model, to_file=plot_path, show_shapes=True, show_layer_names=True
        )
    except Exception:
        pass
