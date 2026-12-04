"""Task 5: first-layer filters and shallow vs deep feature maps (5.1)."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
from keras import layers

from deep_learning_course._plots import save
from ._shared import CIFAR_NAMES, load_cifar
from .task03 import trained_models

INTERPRETATION = ("Płytkie mapy (32x32) zachowują pełną rozdzielczość i przypominają obraz: krawędzie, "
                  "kolory, jasne/ciemne obszary - pole recepcyjne 3x3. Głębokie mapy (8x8) są zgrubne i "
                  "abstrakcyjne, trudne do odczytania przez człowieka, ale każdy piksel widzi duży fragment "
                  "obrazu (pole recepcyjne kilkadziesiąt pikseli) i koduje złożone wzorce.")


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_cifar(fast)
    baseline, model = trained_models(output.parent / "task03", fast)

    weights = baseline.get_layer("conv1").get_weights()[0]
    _, axes = plt.subplots(4, 8, figsize=(10, 5.5))
    for i, ax in enumerate(axes.flat):
        f = weights[:, :, :, i]
        ax.imshow((f - f.min()) / (f.max() - f.min() + 1e-8), interpolation="nearest")
        ax.set_title(str(i), fontsize=7)
        ax.axis("off")
    plt.suptitle("Filtry 3x3x3 warstwy conv1 (CNN baseline) jako obrazy RGB")
    save(output, "baseline_filters", show)

    index = 3
    image = data.x_test[index:index + 1]
    maps = keras.ops.convert_to_numpy(
        keras.Model(baseline.inputs, baseline.get_layer("conv1").output)(image))[0]
    _, axes = plt.subplots(3, 9, figsize=(15, 5.5))
    axes[0, 0].imshow(image[0])
    axes[0, 0].set_title(CIFAR_NAMES[data.y_test[index]])
    axes[0, 0].axis("off")
    for k, ax in enumerate(axes.flat[1:]):
        ax.imshow(maps[:, :, k], cmap="viridis")
        ax.set_title(f"kanał {k}", fontsize=8)
        ax.axis("off")
    plt.suptitle("Mapy cech warstwy conv1 baseline'u (32x32) - jasne = silna aktywacja")
    save(output, "baseline_feature_maps", show)

    conv_names = [layer.name for layer in model.layers if isinstance(layer, layers.Conv2D)]
    extractor = keras.Model(model.inputs, [model.get_layer(conv_names[0]).output,
                                           model.get_layer("ostatni_conv").output])
    shallow, deep = (keras.ops.convert_to_numpy(t)[0] for t in extractor(image, training=False))
    _, axes = plt.subplots(2, 9, figsize=(16, 4.4))
    for row, (name, maps_) in enumerate([(conv_names[0], shallow), ("ostatni_conv", deep)]):
        axes[row, 0].imshow(image[0])
        axes[row, 0].set_title(CIFAR_NAMES[data.y_test[index]], fontsize=9)
        for k in range(8):
            axes[row, k + 1].imshow(maps_[:, :, k], cmap="viridis")
            axes[row, k + 1].set_title(f"{name} {maps_.shape[0]}x{maps_.shape[1]} k{k}", fontsize=7)
        for ax in axes[row]:
            ax.axis("off")
    plt.suptitle("Mapy cech model_cifar: płytkie (góra) vs głębokie (dół)")
    save(output, "shallow_vs_deep_maps", show)
    return {"conv_layers": conv_names, "shallow_map_shape": list(shallow.shape),
            "deep_map_shape": list(deep.shape), "image_class": CIFAR_NAMES[data.y_test[index]],
            "interpretation": INTERPRETATION}
