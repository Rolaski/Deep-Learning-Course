"""Lab 04 checks of convolution arithmetic, residual blocks, and Grad-CAM shapes."""

import unittest

import keras
import numpy as np
from keras import layers

from deep_learning_course.lab04.extra import grad_cam
from deep_learning_course.lab04.task01 import SOBEL_X, conv2d, keras_layers, manual_layers, output_size, tf_conv2d
from deep_learning_course.lab04.task04 import residual_block
from deep_learning_course.lab04.task06 import explain_confusions


class Lab04Tests(unittest.TestCase):
    def test_conv2d_against_tensorflow(self):
        image = np.random.default_rng(0).random((11, 9)).astype("float32")
        kernel = np.random.default_rng(1).normal(size=(3, 3)).astype("float32")
        for stride, padding in [(1, 0), (2, 1), (3, 2)]:
            with self.subTest(stride=stride, padding=padding):
                mine = conv2d(image, kernel, stride, padding)
                np.testing.assert_allclose(mine, tf_conv2d(image, kernel, stride, padding), atol=1e-5)
                self.assertEqual(mine.shape[0], output_size(11, 3, stride, padding))
        self.assertEqual(conv2d(np.zeros((28, 28), "float32"), SOBEL_X, 2, 1).shape, (14, 14))

    def test_manual_shapes_and_parameters(self):
        manual, from_keras = manual_layers(), keras_layers()
        self.assertEqual([m[1:] for m in manual], [k[1:] for k in from_keras])
        self.assertEqual(output_size(7, 3, 2, "same"), 4)

    def test_residual_projection(self):
        inputs = keras.Input(shape=(16, 16, 32))
        same = residual_block(inputs, 32)
        projected = residual_block(inputs, 64, stride=2)
        self.assertEqual(tuple(same.shape[1:]), (16, 16, 32))
        self.assertEqual(tuple(projected.shape[1:]), (8, 8, 64))

    def test_grad_cam_shape_and_range(self):
        inputs = keras.Input(shape=(8, 8, 3))
        x = layers.Conv2D(4, 3, padding="same", activation="relu", name="ostatni_conv")(inputs)
        outputs = layers.Dense(3, activation="softmax")(layers.GlobalAveragePooling2D()(x))
        model = keras.Model(inputs, outputs)
        heatmap, label = grad_cam(model, np.random.default_rng(0).random((8, 8, 3)).astype("float32"))
        self.assertEqual(heatmap.shape, (8, 8))
        self.assertTrue(0 <= label < 3)
        self.assertGreaterEqual(heatmap.min(), -1e-6)
        self.assertLessEqual(heatmap.max(), 1 + 1e-6)

    def test_confusion_interpretation(self):
        def pair(true, predicted):
            return {"true": true, "predicted": predicted, "count": 3}
        self.assertIn("zwierzęta", explain_confusions([pair("kot", "pies")]))
        self.assertIn("pojazdy", explain_confusions([pair("samochód", "ciężarówka")]))
        self.assertIn("tło", explain_confusions([pair("ptak", "samolot")]))


if __name__ == "__main__":
    unittest.main()
