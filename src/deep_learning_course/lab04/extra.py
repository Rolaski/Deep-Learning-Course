"""Extra task: Grad-CAM for the regularized CIFAR-10 CNN."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from deep_learning_course._plots import save
from ._shared import CIFAR_NAMES, load_cifar
from .task03 import trained_models


def grad_cam(model, image: np.ndarray, layer_name: str = "ostatni_conv", class_index=None):
    """Return the Grad-CAM heatmap (resized to the image) and the explained class."""
    helper = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    batch = tf.convert_to_tensor(image[None])
    with tf.GradientTape() as tape:
        maps, predictions = helper(batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        score = predictions[:, class_index]
    gradients = tape.gradient(score, maps)
    weights = tf.reduce_mean(gradients, axis=(1, 2))  # alpha_k
    cam = tf.nn.relu(tf.reduce_sum(maps * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    heatmap = tf.image.resize(cam[..., None], image.shape[:2])[..., 0].numpy()
    return heatmap, class_index


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_cifar(fast)
    _, model = trained_models(output.parent / "task03", fast)
    indices = list(range(6))
    _, axes = plt.subplots(6, 3, figsize=(7.5, 15))
    explained = []
    for row, index in enumerate(indices):
        image = data.x_test[index]
        heatmap, predicted = grad_cam(model, image)
        explained.append({"index": index, "true": CIFAR_NAMES[data.y_test[index]],
                          "predicted": CIFAR_NAMES[predicted]})
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"prawda: {CIFAR_NAMES[data.y_test[index]]}", fontsize=9)
        axes[row, 1].imshow(heatmap, cmap="jet")
        axes[row, 1].set_title("Grad-CAM", fontsize=9)
        axes[row, 2].imshow(image)
        axes[row, 2].imshow(heatmap, cmap="jet", alpha=0.4)
        axes[row, 2].set_title(f"predykcja: {CIFAR_NAMES[predicted]}", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    plt.suptitle("Grad-CAM (warstwa ostatni_conv)")
    save(output, "grad_cam", show)
    return {"layer": "ostatni_conv", "images": explained}
