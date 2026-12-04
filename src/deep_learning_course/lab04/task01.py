"""Task 1: convolution by hand - Sobel filters, stride and padding (1.1), shapes and parameters (1.2)."""

import math
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers

from deep_learning_course._plots import save
from ._shared import FASHION_NAMES, load_fashion

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype="float32")
SOBEL_Y = SOBEL_X.T


def conv2d(image: np.ndarray, kernel: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """Single-channel cross-correlation with zero padding and stride."""
    if padding:
        image = np.pad(image, padding)
    k = kernel.shape[0]
    h_out = (image.shape[0] - k) // stride + 1
    w_out = (image.shape[1] - k) // stride + 1
    out = np.zeros((h_out, w_out), dtype="float32")
    for i in range(h_out):
        for j in range(w_out):
            window = image[i * stride:i * stride + k, j * stride:j * stride + k]
            out[i, j] = np.sum(window * kernel)
    return out


def output_size(n: int, k: int, s: int = 1, p: int | str = 0) -> int:
    """floor((n + 2p - k) / s) + 1; Keras padding="same" gives ceil(n / s)."""
    if p == "same":
        return math.ceil(n / s)
    if p == "valid":
        p = 0
    return (n + 2 * p - k) // s + 1


def manual_layers() -> list[tuple[str, tuple, int]]:
    """Shapes and parameters of the 1.2 network computed without Keras."""
    n1 = output_size(32, 5, 1, "valid")
    conv1 = ("conv2d", (n1, n1, 16), 5 * 5 * 3 * 16 + 16)
    n2 = n1 // 2
    pool = ("max_pooling2d", (n2, n2, 16), 0)
    n3 = output_size(n2, 3, 2, "same")
    conv2 = ("conv2d_1", (n3, n3, 32), 3 * 3 * 16 * 32 + 32)
    flat = n3 * n3 * 32
    return [conv1, pool, conv2, ("flatten", (flat,), 0), ("dense", (10,), (flat + 1) * 10)]


def keras_layers() -> list[tuple[str, tuple, int]]:
    model = keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.Conv2D(16, kernel_size=5, strides=1, padding="valid"),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, kernel_size=3, strides=2, padding="same"),
        layers.Flatten(),
        layers.Dense(10),
    ])
    return [(layer.name, tuple(layer.output.shape[1:]), layer.count_params()) for layer in model.layers]


def tf_conv2d(image, kernel, stride, padding) -> np.ndarray:
    """Reference on the CPU: Ampere GPUs use TF32 for convolutions (errors around 1e-3)."""
    pad = [[0, 0], [padding, padding], [padding, padding], [0, 0]]
    with tf.device("/CPU:0"):
        x = tf.constant(image[None, :, :, None])
        k = tf.constant(kernel[:, :, None, None])
        return tf.nn.conv2d(x, k, strides=stride, padding=pad).numpy()[0, :, :, 0]


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_fashion(fast)
    square = np.zeros((28, 28), dtype="float32")
    square[8:20, 8:20] = 1.0
    fashion_image = data.x_test[0, :, :, 0]
    _, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for r, (name, image) in enumerate([("kwadrat", square), ("Fashion-MNIST", fashion_image)]):
        gx, gy = conv2d(image, SOBEL_X), conv2d(image, SOBEL_Y)
        magnitude = np.sqrt(gx**2 + gy**2)
        for c, (title, img) in enumerate([("oryginał", image), ("Sobel X", gx), ("Sobel Y", gy),
                                          ("moduł gradientu", magnitude)]):
            handle = axes[r, c].imshow(img, cmap="gray" if c in (0, 3) else "RdBu_r")
            axes[r, c].set_title(f"{name}: {title}")
            axes[r, c].axis("off")
            plt.colorbar(handle, ax=axes[r, c], fraction=0.046)
    plt.suptitle(f"Filtry Sobela - splot ręczny 28x28 -> 26x26 (obraz: {FASHION_NAMES[data.y_test[0]]})")
    save(output, "sobel", show)

    mine = conv2d(fashion_image, SOBEL_X, stride=2, padding=1)
    reference = tf_conv2d(fashion_image, SOBEL_X, 2, 1)
    difference = float(np.abs(mine - reference).max())
    print(f"splot2d stride=2 padding=1: kształt {mine.shape}, max różnica z tf.nn.conv2d = {difference:.2e}")

    manual, from_keras = manual_layers(), keras_layers()
    print(f"{'warstwa':<16}{'ręcznie':>22}{'Keras':>22}")
    for (name, shape, params), (_, k_shape, k_params) in zip(manual, from_keras):
        print(f"{name:<16}{str(shape) + ' / ' + str(params):>22}{str(k_shape) + ' / ' + str(k_params):>22}")
    matches = all(m[1] == k[1] and m[2] == k[2] for m, k in zip(manual, from_keras))
    return {
        "conv_output_shape": list(mine.shape), "max_difference_vs_tensorflow": difference,
        "conv_matches_tensorflow": difference < 1e-5,
        "manual_layers": [list(m) for m in manual], "keras_layers": [list(k) for k in from_keras],
        "manual_matches_keras": matches,
        "conv2d_32_rgb_params": 3 * 3 * 3 * 32 + 32, "dense_32_on_32x32x3_params": 3072 * 32 + 32,
        "control_question_64x64x3_conv20_k5": {"shape": [output_size(64, 5), output_size(64, 5), 20],
                                               "params": 5 * 5 * 3 * 20 + 20},
    }
