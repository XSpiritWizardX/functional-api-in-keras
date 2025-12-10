import numpy as np
import tensorflow as tf

from functional_api_lab import (
    build_base_model,
    build_batchnorm_model,
    build_dropout_model,
    build_base_model as build_tanh_model,  # reused with activation override
    compile_model,
    make_synthetic_data,
    train_and_evaluate,
)


def test_base_model_shapes_and_layers():
    model = build_base_model()
    assert model.input_shape == (None, 20)
    assert model.output_shape == (None, 1)

    dense_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
    assert len(dense_layers) == 3  # two hidden + one output
    assert dense_layers[0].activation.__name__ == "relu"
    assert dense_layers[1].activation.__name__ == "relu"
    assert dense_layers[2].activation.__name__ == "sigmoid"


def test_dropout_model_has_two_dropout_layers():
    model = build_dropout_model(rate=0.5)
    dropout_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)]
    assert len(dropout_layers) == 2
    assert all(abs(layer.rate - 0.5) < 1e-9 for layer in dropout_layers)


def test_batchnorm_model_has_batchnorm_after_each_hidden():
    model = build_batchnorm_model()
    batchnorm_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
    assert len(batchnorm_layers) == 2


def test_tanh_variant_uses_tanh_activation():
    tanh_model = build_tanh_model(activation="tanh")
    dense_layers = [layer for layer in tanh_model.layers if isinstance(layer, tf.keras.layers.Dense)]
    assert dense_layers[0].activation.__name__ == "tanh"
    assert dense_layers[1].activation.__name__ == "tanh"


def test_synthetic_data_shapes_and_reproducibility():
    data1 = make_synthetic_data(input_dim=10, train_samples=5, test_samples=3, seed=123)
    data2 = make_synthetic_data(input_dim=10, train_samples=5, test_samples=3, seed=123)

    assert data1.x_train.shape == (5, 10)
    assert data1.y_train.shape == (5, 1)
    assert data1.x_test.shape == (3, 10)
    assert data1.y_test.shape == (3, 1)

    # Check determinism with the same seed.
    assert np.allclose(data1.x_train, data2.x_train)
    assert np.array_equal(data1.y_train, data2.y_train)


def test_training_pipeline_runs_end_to_end():
    data = make_synthetic_data(input_dim=20, train_samples=64, test_samples=16, seed=1)
    model = build_base_model()
    compile_model(model)

    # One quick epoch to ensure fit/evaluate wiring works.
    loss, accuracy = train_and_evaluate(model, data, epochs=1, batch_size=16)

    assert loss >= 0
    assert 0.0 <= accuracy <= 1.0
