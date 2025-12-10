"""
Functional API lab for Keras.

This script mirrors the lab instructions: it shows how to build a simple
Functional API model, then variations with dropout, tanh activations, and
batch normalization. It uses synthetic data so you can run it without
downloading a dataset.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Model

# Silence noisy TF warnings so the training log is easier to read.
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")


@dataclass
class DataSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def make_synthetic_data(
    input_dim: int = 20,
    train_samples: int = 1000,
    test_samples: int = 200,
    seed: int = 42,
) -> DataSplit:
    """Create reproducible synthetic data for quick demos."""
    rng = np.random.default_rng(seed)
    x_train = rng.random((train_samples, input_dim), dtype=np.float32)
    y_train = rng.integers(0, 2, size=(train_samples, 1), dtype=np.int32)
    x_test = rng.random((test_samples, input_dim), dtype=np.float32)
    y_test = rng.integers(0, 2, size=(test_samples, 1), dtype=np.int32)
    return DataSplit(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)


def build_base_model(input_dim: int = 20, activation: str = "relu") -> Model:
    """Two hidden layers and a sigmoid output."""
    inputs = Input(shape=(input_dim,), name="input_layer")
    x = Dense(64, activation=activation, name="dense_1")(inputs)
    x = Dense(64, activation=activation, name="dense_2")(x)
    outputs = Dense(1, activation="sigmoid", name="output")(x)
    return Model(inputs=inputs, outputs=outputs, name=f"functional_{activation}")


def build_dropout_model(input_dim: int = 20, rate: float = 0.5) -> Model:
    """Add dropout after each hidden layer to combat overfitting."""
    inputs = Input(shape=(input_dim,), name="input_layer")
    x = Dense(64, activation="relu", name="dense_1")(inputs)
    x = Dropout(rate, name="dropout_1")(x)
    x = Dense(64, activation="relu", name="dense_2")(x)
    x = Dropout(rate, name="dropout_2")(x)
    outputs = Dense(1, activation="sigmoid", name="output")(x)
    return Model(inputs=inputs, outputs=outputs, name="functional_dropout")


def build_batchnorm_model(input_dim: int = 20) -> Model:
    """Add batch normalization after each hidden layer for stability."""
    inputs = Input(shape=(input_dim,), name="input_layer")
    x = Dense(64, activation="relu", name="dense_1")(inputs)
    x = BatchNormalization(name="batch_norm_1")(x)
    x = Dense(64, activation="relu", name="dense_2")(x)
    x = BatchNormalization(name="batch_norm_2")(x)
    outputs = Dense(1, activation="sigmoid", name="output")(x)
    return Model(inputs=inputs, outputs=outputs, name="functional_batchnorm")


def compile_model(model: Model) -> None:
    """Compile with Adam and binary crossentropy as in the lab."""
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])


def train_and_evaluate(
    model: Model,
    data: DataSplit,
    epochs: int = 10,
    batch_size: int = 32,
) -> Tuple[float, float]:
    """Fit the model and return test loss/accuracy."""
    model.fit(
        data.x_train,
        data.y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )
    loss, accuracy = model.evaluate(data.x_test, data.y_test, verbose=1)
    return loss, accuracy


def run_variant(
    name: str,
    builder: Callable[[], Model],
    data: DataSplit,
    epochs: int,
    batch_size: int,
) -> None:
    """Build, compile, train, and evaluate a single variant."""
    print(f"\n=== Running variant: {name} ===")
    model = builder()
    model.summary()
    compile_model(model)
    loss, accuracy = train_and_evaluate(model, data, epochs=epochs, batch_size=batch_size)
    print(f"{name} -> test loss: {loss:.4f} | test accuracy: {accuracy:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keras Functional API lab runner (base, dropout, tanh, batchnorm)."
    )
    parser.add_argument(
        "--variant",
        choices=["base", "dropout", "tanh", "batchnorm", "all"],
        default="all",
        help="Which model variant to run.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = make_synthetic_data()

    variants: dict[str, Callable[[], Model]] = {
        "base": build_base_model,
        "dropout": build_dropout_model,
        "tanh": lambda: build_base_model(activation="tanh"),
        "batchnorm": build_batchnorm_model,
    }

    if args.variant == "all":
        for name, builder in variants.items():
            run_variant(name, builder, data, epochs=args.epochs, batch_size=args.batch_size)
    else:
        run_variant(args.variant, variants[args.variant], data, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
