# Functional API in Keras Lab

This repo contains a runnable version of the Keras Functional API and explores dropout, activation changes, and batch normalization on a tiny synthetic dataset.

## Prerequisites
- Python 3.12+
- pipenv (already installed in this environment) or pip
- TensorFlow 2.16.2 (CPU build is fine) and NumPy

### Install dependencies
- With pipenv (recommended):
  ```bash
  pipenv install --skip-lock
  ```
- With pip:
  ```bash
  pip install -r requirements.txt
  ```
If you are in a restricted environment, ask for network access or install packages offline before running.

## Run the lab script
The script trains on generated data (20 input features, 1k train / 200 test samples) so no downloads are needed.

- Run all variants (base, dropout, tanh, batchnorm):
  ```bash
  python functional_api_lab.py
  ```
- Run a single variant:
  ```bash
  python functional_api_lab.py --variant dropout
  ```
- Adjust training:
  ```bash
  python functional_api_lab.py --epochs 5 --batch-size 64
  ```

Each run prints the model summary, trains for the requested epochs, and reports test loss/accuracy on the synthetic holdout set.

## What is covered
- Building a Functional API model with two dense hidden layers
- Adding dropout layers after each hidden layer
- Swapping ReLU for tanh activations
- Adding batch normalization for training stability

## Run tests
- With pipenv:
  ```bash
  pipenv run pytest
  ```
- With pip:
  ```bash
  pytest
  ```

If you need a quick check without training all variants, the tests include a short end-to-end fit/evaluate smoke test that runs a single epoch on synthetic data. TensorFlow must be installed for tests to run.
