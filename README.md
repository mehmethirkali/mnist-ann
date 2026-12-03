# MNIST Digit Classifier — Fully Connected Neural Network

A small multilayer perceptron (MLP) in Keras that classifies handwritten digits from the MNIST dataset and reaches **97.5% test accuracy**. The notebook is heavily commented, including notes on when to use which activation function, so it also works as a learning reference.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mehmethirkali/mnist-ann/blob/main/mnist_ann.ipynb)

![MNIST samples](docs/samples.png)

## Model

| Layer | Units | Activation | Parameters |
|---|---|---|---|
| Input | 784 (28×28 flattened) | – | – |
| Dense | 512 | ReLU | 401,920 |
| Dense | 256 | tanh | 131,328 |
| Dense (output) | 10 | softmax | 2,570 |
| **Total** | | | **535,818** |

## Training

- Inputs are flattened to 784-dim vectors and scaled to `[0, 1]`. Labels are one-hot encoded.
- Optimizer: Adam. Loss: categorical cross-entropy. Batch size: 64.
- 20% of the training set is held out for validation.
- `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` and `ModelCheckpoint` keep the best model.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **97.53%** |
| Test loss | 0.078 |

| Accuracy | Loss |
|---|---|
| ![accuracy](docs/accuracy.png) | ![loss](docs/loss.png) |

Validation loss reaches its minimum after the second epoch and then starts rising while training loss keeps falling, which is the onset of overfitting. Early stopping ends training three epochs later and restores the weights from the best epoch.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook mnist_ann.ipynb
```

MNIST is downloaded automatically by Keras on the first run. The trained models (`ann_best_model.h5`, `final_mnist_model.h5`) are written next to the notebook and are not committed.
