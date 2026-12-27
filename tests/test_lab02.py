"""Lab 02 checks against autograd, finite differences, and framework parameter counts."""

import unittest

import numpy as np
import torch
from sklearn.datasets import make_blobs

from deep_learning_course.lab02._shared import X_XOR, Y_XOR
from deep_learning_course.lab02.extra import NumpyMLP, spiral
from deep_learning_course.lab02.task01 import Perceptron
from deep_learning_course.lab02.task02 import autograd_differences, gradient_norms
from deep_learning_course.lab02.task03 import broken_backward, gradient_check, init_params, train_xor
from deep_learning_course.lab02.task04 import parameter_count, sequential_mlp
from deep_learning_course.lab02.task05 import MLP, evaluate, train_epoch
from deep_learning_course.lab02.task06 import summarize_capacity


class Lab02Tests(unittest.TestCase):
    def test_perceptron_separable_and_xor(self):
        x, y = make_blobs(n_samples=100, centers=[[-2, -2], [2, 2]], cluster_std=0.5, random_state=0)
        model = Perceptron(2).fit(x, y, epochs=50)
        self.assertEqual(model.errors[-1], 0)
        self.assertEqual(np.mean(model.predict(x) == y), 1.0)
        xor = Perceptron(2).fit(X_XOR, Y_XOR, epochs=100)
        self.assertGreater(min(xor.errors), 0)
        self.assertLessEqual(np.mean(xor.predict(X_XOR) == Y_XOR), 0.75)

    def test_activation_derivatives_match_autograd(self):
        z = np.linspace(-4, 4, 81)
        self.assertLess(max(autograd_differences(z).values()), 1e-6)

    def test_vanishing_gradient_with_sigmoid(self):
        torch.manual_seed(0)
        x, y = torch.randn(32, 64), torch.randn(32, 1)
        sigmoid, relu = gradient_norms("sigmoid", x, y), gradient_norms("relu", x, y)
        self.assertEqual(len(sigmoid), 21)
        self.assertLess(sigmoid[0] / sigmoid[-1], 1e-3)
        self.assertGreater(relu[0] / relu[-1], 1e-2)

    def test_manual_backprop(self):
        y = Y_XOR.reshape(-1, 1).astype(float)
        self.assertLess(max(gradient_check(init_params(seed=3), X_XOR, y).values()), 1e-7)
        broken = gradient_check(init_params(seed=3), X_XOR, y, backward_fn=broken_backward)
        self.assertGreater(broken["W1"], 1e-3)
        params, history = train_xor(3000)
        self.assertLess(history[-1], 0.05)

    def test_numpy_mlp_backward_against_torch(self):
        x, y = spiral(per_class=10)
        mlp = NumpyMLP([2, 5, 4, 3], seed=1)
        p = mlp.forward(x)
        mlp.backward(y)
        weights = [torch.tensor(w, requires_grad=True) for w in mlp.W]
        biases = [torch.tensor(b, requires_grad=True) for b in mlp.b]
        h = torch.tensor(x)
        for layer, (w, b) in enumerate(zip(weights, biases)):
            h = h @ w + b
            if layer < len(weights) - 1:
                h = torch.relu(h)
        loss = torch.nn.functional.cross_entropy(h, torch.tensor(y))
        loss.backward()
        self.assertAlmostEqual(mlp.loss(p, y), loss.item(), places=10)
        for grad, w in zip(mlp.dW, weights):
            np.testing.assert_allclose(grad, w.grad.numpy(), atol=1e-12)

    def test_parameter_counts(self):
        self.assertEqual(parameter_count([2, 16, 16, 1]), ([48, 272, 17], 337))
        model = sequential_mlp([2, 64, 32, 8, 1], "test")
        self.assertEqual(model.count_params(), parameter_count([2, 64, 32, 8, 1])[1])
        self.assertEqual(sum(p.numel() for p in MLP().parameters()), 337)

    def test_pytorch_loop_weighted_by_batch(self):
        torch.manual_seed(0)
        x, y = torch.randn(10, 2), (torch.rand(10) > 0.5).float()
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)
        model = MLP().to("cuda" if torch.cuda.is_available() else "cpu")
        loss_fn = torch.nn.BCEWithLogitsLoss()
        loss, acc = evaluate(model, loader, loss_fn)
        with torch.no_grad():
            logits = model(x.to(next(model.parameters()).device)).cpu()
        self.assertAlmostEqual(loss, loss_fn(logits, y).item(), places=5)
        self.assertAlmostEqual(acc, ((logits > 0).float() == y).float().mean().item())
        train_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.1), loss_fn)

    def test_capacity_conclusion(self):
        def row(train, val):
            return {"parameters": 9, "train_accuracy": train, "val_accuracy": val, "gap": train - val}
        table = {"1x2": row(0.85, 0.85), "1x8": row(0.93, 0.91), "3x64": row(0.99, 0.89)}
        confirmed, text = summarize_capacity(table, "1x8", "3x64")
        self.assertTrue(confirmed)
        self.assertIn("Hipoteza potwierdzona.", text)
        table["3x64"] = row(0.93, 0.91)
        self.assertFalse(summarize_capacity(table, "1x8", "3x64")[0])


if __name__ == "__main__":
    unittest.main()
