# Handwritten Digit Recognition

This project trains machine learning models to recognize handwritten digits using the MNIST dataset. It includes a baseline dense neural network and a convolutional neural network (CNN), evaluation metrics, and prediction visualizations.

## Project Contents

- `mnist_cnn.ipynb` - Notebook for training, evaluating, and visualizing MNIST digit recognition models.
- `train_mnist.py` - Reusable script to train and save the CNN model.
- `requirements.txt` - Python dependencies.
- `.gitignore` - Files and folders to ignore in version control.

## Setup

1. Create a Python environment.

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install requirements.

```bash
pip install -r "requirements.txt"
```

## Run the notebook

Open `mnist_cnn.ipynb` in Jupyter and run all cells.

## Run the training script

```bash
python train_mnist.py
```

This will train a CNN model, evaluate it on the test set, save the model under `saved_models/`, and display a sample prediction chart.

## Notes

- The model uses the Keras MNIST dataset built into TensorFlow.
- `train_mnist.py` includes simple baseline model training and sample visualizations.
- No pre-trained weights are included, but the script saves trained weights after running.
