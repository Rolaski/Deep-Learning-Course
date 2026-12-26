# Deep Learning Course

Python 3.12, Ubuntu on WSL2, NVIDIA GPU, PyCharm Pro.

- [1. Setup](#1-setup)
- [2. Project layout](#2-project-layout)
- [3. How to run a lab](#3-how-to-run-a-lab)
- [4. Lab 01: tensors and gradient descent](#4-lab-01-tensors-and-gradient-descent)
- [5. Lab 02: perceptron and MLP](#5-lab-02-perceptron-and-mlp)
- [6. Lab 03: training networks in Keras](#6-lab-03-training-networks-in-keras)
- [7. Lab 04: CNN and transfer learning](#7-lab-04-cnn-and-transfer-learning)
- [8. Lab 05: tabular data in PyTorch](#8-lab-05-tabular-data-in-pytorch)
- [9. Tests](#9-tests)

## 1. Setup

Run once in Ubuntu from the project directory:

```bash
sudo apt install python3.12-venv python3-tk
python3 -m venv .local/venv
.local/venv/bin/python -m pip install -r requirements.txt
.local/venv/bin/python -m pip install --no-deps -e .
```

Check that TensorFlow and PyTorch see the GPU:

```bash
.local/venv/bin/python -m deep_learning_course.environment
```

In PyCharm, select **Add Interpreter → On WSL → Ubuntu → Existing** and
choose `/mnt/d/Github/Deep-Learning-Course/.local/venv/bin/python`.

## 2. Project layout

| Path | Content |
|---|---|
| `src/deep_learning_course/labXX/` | lab code: `task01.py`–`task06.py`, `extra.py`, `_shared.py` |
| `Lessons/` | original notebooks (local only) |
| `data/` | datasets; Keras datasets and pretrained weights in `data/keras/` |
| `outputs/labXX/taskYY/` | plots, `results.json`, saved models |
| `tests/` | unit tests |

## 3. How to run a lab

All labs work the same way. Each lab opens a console menu:

```
1–6  single task
7    extra task
8    whole lab (tasks 1–7 in order)
0    exit
```

### From PyCharm

1. Choose a run configuration in the toolbar: `Lab 01` … `Lab 04`,
   or `Lab 0X (szybko)` for the fast mode.
2. Click **Run** and type the task number in the Run window.

Without the run configurations (they are stored locally in `.idea/runConfigurations/`),
run the file `src/deep_learning_course/labXX/__main__.py`.

### From the terminal

```bash
.local/venv/bin/python -m deep_learning_course.lab01   # menu
.local/venv/bin/python -m deep_learning_course.lab01 --task 3      # one task, no menu
.local/venv/bin/python -m deep_learning_course.lab01 --task all    # whole lab, no menu
```

### Options

| Option | Effect |
|---|---|
| `--task N` / `--task all` | run once without the menu |
| `--fast` | reduced data and epochs, for checking that code runs |
| `--show` | display plots in addition to saving them |

### Recommended order

Run the labs in order: 01 → 02 → 03 → 04 → 05. Inside a lab, option 8 runs all tasks in order.
For a first check, use `--fast`, then run the full mode for the report.

## 4. Lab 01: tensors and gradient descent

```bash
.local/venv/bin/python -m deep_learning_course.lab01
```

| Task | Content |
|---|---|
| 1 | tensors and vectorization, CPU vs GPU |
| 2 | gradients and autograd, gradient check |
| 3 | linear regression with gradient descent |
| 4 | learning rate and stability threshold |
| 5 | mini-batches and SGD |
| 6 | polynomials and regularization |
| 7 | extra: Rosenbrock function |

- Data: California Housing (`data/`).
- Results: `outputs/lab01/` (also with `--fast`).
- The original mini-batch `lr=0.05` diverges on the full dataset. Results preserve that
  observation and add a comparison using a conservative training-data bound.

## 5. Lab 02: perceptron and MLP

```bash
.local/venv/bin/python -m deep_learning_course.lab02
```

| Task | Content |
|---|---|
| 1 | Rosenblatt perceptron, failure on XOR |
| 2 | activation derivatives vs autograd, vanishing gradient |
| 3 | MLP from scratch: backpropagation and gradient check |
| 4 | Keras MLP: Sequential and Functional API, parameter counts |
| 5 | the same MLP in PyTorch: training loop |
| 6 | network capacity: 3x3 grid of depths and widths |
| 7 | extra: NumPy MLP on the spiral dataset |

- Data: generated in code (no downloads).
- Results: `outputs/lab02/`, fast mode `outputs/lab02-fast/`.
- Full mode on an RTX 3060: about 10 min.

## 6. Lab 03: training networks in Keras

```bash
.local/venv/bin/python -m deep_learning_course.lab03
```

| Task | Content |
|---|---|
| 1 | Fashion-MNIST MLP, confusion matrix, error analysis |
| 2 | California Housing regression vs mean and linear baselines |
| 3 | callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau |
| 4 | optimizers and Adam learning rate |
| 5 | overfitting: Dropout, L2, BatchNorm |
| 6 | saving and loading models, resuming training |
| 7 | extra: custom callback and CosineDecay |

- Data: Fashion-MNIST (downloaded on first run), California Housing.
- Results: `outputs/lab03/`, fast mode `outputs/lab03-fast/`.
- Task 3 compares its test MAE with task 2 when task 2 results exist.
- Full mode on an RTX 3060: about 16 min.

## 7. Lab 04: CNN and transfer learning

```bash
.local/venv/bin/python -m deep_learning_course.lab04
```

| Task | Content |
|---|---|
| 1 | convolution by hand, Sobel filters, shapes and parameters |
| 2 | CNN vs MLP on Fashion-MNIST |
| 3 | CIFAR-10: baseline CNN and CNN with BatchNorm, Dropout, augmentation |
| 4 | residual blocks and mini-ResNet |
| 5 | first-layer filters, shallow vs deep feature maps |
| 6 | transfer learning with MobileNetV2, confusion matrix, final table |
| 7 | extra: Grad-CAM |

- Data: Fashion-MNIST, CIFAR-10 (170 MB) and MobileNetV2 weights, downloaded on first run.
- Results: `outputs/lab04/`, fast mode `outputs/lab04-fast/`.
- Full mode on an RTX 3060: about 30 min (tasks 3 and 4 take about 10 min each).
- Task dependencies:
  - tasks 5 and 7 load the models saved by task 3 (trained automatically if missing),
  - the final table of task 6 reads the results of tasks 3 and 4.
- TensorFlow convolutions on Ampere GPUs use TF32, so the manual convolution in task 1
  is checked against a CPU reference.

## 8. Lab 05: tabular data in PyTorch

```bash
.local/venv/bin/python -m deep_learning_course.lab05
```

| Task | Content | Notebook tasks |
|---|---|---|
| 1 | `Dataset`, `DataLoader`, MLP training loop, early stopping, saved weights and scaler | 1.1, 2.1 |
| 2 | LogReg, random forest and HistGB baselines, decision threshold, Platt calibration | 3.1, 3.2 |
| 3 | California Housing regression, residual analysis | 4.1 |
| 4 | data leakage: scaler, feature selection, oversampling, target proxy, patient groups | 5.1, 5.2 |
| 5 | cross-validation, Nadeau-Bengio intervals, bootstrap, MLP vs LogReg | 6.1 |
| 6 | permutation importance, random search | 7.1, 8.1 |
| 7 | extra: nested cross-validation on pure noise | extra |

- Data: Breast Cancer Wisconsin (included in scikit-learn, recoded so that 1 = malignant),
  California Housing (`data/`), synthetic data.
- Results: `outputs/lab05/`, fast mode `outputs/lab05-fast/`.
- Full mode on an RTX 4050 Laptop: about 15 min.
- The tasks are independent: tasks 2 and 5 retrain the small network of task 1 in a few seconds.
- The test set is used only for final reports. Epochs, thresholds, calibration, and hyperparameters
  are selected on validation data or with cross-validation.

## 9. Tests

```bash
.local/venv/bin/python -m unittest discover -s tests -v
```
