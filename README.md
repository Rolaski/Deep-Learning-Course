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
- [9. Lab 06: dimensionality reduction and autoencoders](#9-lab-06-dimensionality-reduction-and-autoencoders)
- [10. Lab 07: VAE and GAN](#10-lab-07-vae-and-gan)
- [11. Mini-project: anomaly detection](#11-mini-project-anomaly-detection)
- [12. Written answers and report material](#12-written-answers-and-report-material)
- [13. Tests](#13-tests)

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
| `src/project/` | mini-project: code and the notebook `mini_projekt.ipynb` |
| `Lessons/` | original notebooks (local only) |
| `data/` | datasets; Keras datasets and pretrained weights in `data/keras/` |
| `outputs/labXX/taskYY/` | plots, `results.json`, saved models |
| `docs/` | answers to the control questions, results for the report (in Polish) |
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

1. Choose a run configuration in the toolbar: `Lab 0X`,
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

Run the labs in order: 01 → 02 → 03 → 04 → 05 → 06 → 07. Inside a lab, option 8 runs all tasks in order.
For a first check, use `--fast`, then run the full mode for the report.

## 4. Lab 01: tensors and gradient descent

```bash
.local/venv/bin/python -m deep_learning_course.lab01
```

| Task | Content | Notebook tasks |
|---|---|---|
| 1 | tensors and vectorization, CPU vs GPU | 1.1, 1.2 |
| 2 | gradients and autograd, gradient check | 2.1, 2.2 |
| 3 | linear regression with gradient descent | 3.1, 3.2 |
| 4 | learning rate and stability threshold | 4.1 |
| 5 | mini-batches and SGD | 5.1 |
| 6 | polynomials and regularization | 6.1, 6.2 |
| 7 | extra: Rosenbrock function | extra |

- Data: California Housing (`data/`).
- Results: `outputs/lab01/` (also with `--fast`).
- The original mini-batch `lr=0.05` diverges on the full dataset. Results preserve that
  observation and add a comparison using a conservative training-data bound.

## 5. Lab 02: perceptron and MLP

```bash
.local/venv/bin/python -m deep_learning_course.lab02
```

| Task | Content | Notebook tasks |
|---|---|---|
| 1 | Rosenblatt perceptron, failure on XOR | 1.1, 1.2 |
| 2 | activation derivatives vs autograd, vanishing gradient | 2.1, 2.2 |
| 3 | MLP from scratch: backpropagation and gradient check | 3.1, 3.2 |
| 4 | Keras MLP: Sequential and Functional API, parameter counts | 4.1, 4.2 |
| 5 | the same MLP in PyTorch: training loop | 5.1 |
| 6 | network capacity: 3x3 grid of depths and widths | 6.1 |
| 7 | extra: NumPy MLP on the spiral dataset | extra |

- Data: generated in code (no downloads).
- Results: `outputs/lab02/`, fast mode `outputs/lab02-fast/`.
- Full mode on an RTX 3060: about 10 min.

## 6. Lab 03: training networks in Keras

```bash
.local/venv/bin/python -m deep_learning_course.lab03
```

| Task | Content | Notebook tasks |
|---|---|---|
| 1 | Fashion-MNIST MLP, confusion matrix, error analysis | 1.1, 1.2 |
| 2 | California Housing regression vs mean and linear baselines | 2.1, 2.2 |
| 3 | callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau | 3.1 |
| 4 | optimizers and Adam learning rate | 4.1, 4.2 |
| 5 | overfitting: Dropout, L2, BatchNorm | 5.1, 5.2 |
| 6 | saving and loading models, resuming training | 6.1 |
| 7 | extra: custom callback and CosineDecay | extra |

- Data: Fashion-MNIST (downloaded on first run), California Housing.
- Results: `outputs/lab03/`, fast mode `outputs/lab03-fast/`.
- Task 3 compares its test MAE with task 2 when task 2 results exist.
- Full mode on an RTX 3060: about 16 min.
- Two results differ from what the notebook suggests (three random seeds each):
  - task 3: early stopping ends the training for one seed (epoch 62), the other two use all 200 epochs.
    `ReduceLROnPlateau` lowers the learning rate to 1e-5, the validation loss keeps improving in the
    third decimal place, and `min_delta=0` counts every improvement,
  - task 5: L2 limits the growth of the validation loss, but hardly reduces the train-validation accuracy
    gap (0.180 vs 0.186 without regularization; Dropout: 0.105).

## 7. Lab 04: CNN and transfer learning

```bash
.local/venv/bin/python -m deep_learning_course.lab04
```

| Task | Content | Notebook tasks |
|---|---|---|
| 1 | convolution by hand, Sobel filters, shapes and parameters | 1.1, 1.2 |
| 2 | CNN vs MLP on Fashion-MNIST | 2.1 |
| 3 | CIFAR-10: baseline CNN and CNN with BatchNorm, Dropout, augmentation | 3.1 |
| 4 | residual blocks and mini-ResNet | 4.1 |
| 5 | first-layer filters, shallow vs deep feature maps | 5.1 |
| 6 | transfer learning with MobileNetV2, confusion matrix, final table | 6.1, 6.2, 6.3 |
| 7 | extra: Grad-CAM | extra |

- Data: Fashion-MNIST, CIFAR-10 (170 MB) and MobileNetV2 weights, downloaded on first run.
- Results: `outputs/lab04/`, fast mode `outputs/lab04-fast/`.
- Full mode on an RTX 3060: about 30 min (tasks 3 and 4 take about 10 min each).
- Task dependencies:
  - tasks 5 and 7 load the models saved by task 3 (trained automatically if missing),
  - the final table of task 6 reads the results of tasks 3 and 4.
- The CNN of task 2 is close to the 0.91 expected in the notebook: test accuracy 0.9097 in the
  main run and 0.9115, 0.9161 and 0.9175 in three repetitions.
- The mini-ResNet of task 4 reaches 0.785 in the main run, below the expected 0.80, and 0.801 ± 0.017 over
  three seeds. With `CosineDecay` instead of `ReduceLROnPlateau` it reaches 0.817 ± 0.003 (separate
  experiment, described in `docs/sprawozdanie_materialy.md`).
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

## 9. Lab 06: dimensionality reduction and autoencoders

```bash
.local/venv/bin/python -m deep_learning_course.lab06
```

| Task | Content | Notebook tasks |
|---|---|---|
| 1 | PCA variance and reconstructions, PCA by hand with SVD, TruncatedSVD, LDA | 2.1, 3.1 |
| 2 | dense autoencoders with 2 and 32 latent dimensions vs PCA | 4.1 |
| 3 | reconstruction error vs latent size, linear autoencoder vs PCA | 5.1, 6.1 |
| 4 | k-means in pixel, PCA and latent spaces, contingency table, t-SNE | 7.1 |
| 5 | denoising autoencoder, convolutional autoencoder | 8.1, 9.1 |
| 6 | anomaly detection with the reconstruction error (digit 9) | 10.1 |
| 7 | extra: sparse autoencoder, comparison of anomaly classes 0, 1 and 9 | extra |

- Data: MNIST (downloaded on first run).
- Results: `outputs/lab06/`, fast mode `outputs/lab06-fast/`.
- Full mode on an RTX 4050 Laptop: about 25 min (tasks 3, 5 and 7 take 6–8 min each).
- Tasks 4 and 5 load the autoencoders saved by task 2 (trained automatically if missing).
- Two results are lower than the notebook suggests, and stay so for three random seeds:
  - k-means on the 32-dimensional latent space reaches ARI 0.41–0.44, close to raw pixels (0.41),
  - ROC-AUC for digit 9 as the anomaly is 0.60–0.66: its mean reconstruction
    error is lower than that of the normal digits 2, 5 and 8.

## 10. Lab 07: VAE and GAN

```bash
.local/venv/bin/python -m deep_learning_course.lab07
```

| Task | Content | Notebook tasks |
|---|---|---|
| 1 | VAE: reparameterization trick, loss in a custom `train_step`, latent space | 2.1, 2.2 |
| 2 | interpolation in pixel space and in the VAE latent space | 2.3 |
| 3 | weight of the KL term (β = 0.1, 1, 4) | 2.4 |
| 4 | DCGAN in Keras: generator, custom `train_step`, training diagnostics | 3.1, 3.2 |
| 5 | linear vs spherical interpolation, mode collapse, nearest training images | 3.3, 3.4 |
| 6 | the same DCGAN in PyTorch | 4.1 (optional) |
| 7 | extra: FID-lite, Fréchet distance in the classifier feature space | extra |

- Data: MNIST and Fashion-MNIST (downloaded on first run).
- Results: `outputs/lab07/`, fast mode `outputs/lab07-fast/`.
- Full mode on an RTX 4050 Laptop: about 12 min.
- Task dependencies (missing models are trained automatically):
  - task 2 loads the VAE saved by task 1,
  - task 5 loads the generator saved by task 4,
  - task 7 loads the models saved by tasks 4, 5 and 6.
- The PyTorch GAN trains for 10 epochs and the Keras GAN for 30, as in the notebook, so their
  FID-lite values do not compare the frameworks.

## 11. Mini-project: anomaly detection

```bash
.local/venv/bin/python -m project
```

An autoencoder is trained on nine Fashion-MNIST classes; the tenth class is the anomaly.

**Hypothesis (fixed before the experiment):** averaged over the 10 classes, the ROC-AUC of the kNN distance in the
latent space is at least 0.05 higher than that of the reconstruction error of the same autoencoder.

| Task | Content |
|---|---|
| 1 | verification of the hypothesis; baselines: PCA reconstruction error, kNN on raw pixels |
| 2 | improvement: denoising autoencoder |

- 10 anomaly classes × 3 seeds, 30 trained networks per task.
- Results: `outputs/project/`, fast mode `outputs/project-fast/`. Every finished run is saved in `runs/`, so an
  interrupted training continues where it stopped.
- The latent size (16) and the number of neighbours (5) are fixed in advance, thresholds come from normal validation
  images, and the test set is used only for the final evaluation.
- The notebook `src/project/mini_projekt.ipynb` runs the same code and contains the saved results.

**Result: hypothesis not confirmed.** Mean over 10 classes ± standard deviation over 3 seeds:

| Method | ROC-AUC |
|---|---|
| kNN on raw pixels | **0.731 ± 0.001** |
| autoencoder, reconstruction error | 0.698 ± 0.001 |
| autoencoder, kNN in the latent space | 0.695 ± 0.003 |
| denoising autoencoder, kNN in the latent space | 0.675 ± 0.015 |
| PCA, reconstruction error | 0.665 ± 0.000 |
| denoising autoencoder, reconstruction error | 0.658 ± 0.004 |

- The latent kNN changes ROC-AUC by -0.003 (95% CI [-0.084; 0.078], Wilcoxon p = 0.72). It helps for sneakers and
  dresses, and hurts for shirts, pullovers, and T-shirts.
- An exploratory analysis added after the main result shows which normal classes look like anomalies: sandals for the
  latent kNN, bags for the reconstruction error.

## 12. Written answers and report material

- [`docs/pytania_kontrolne.md`](docs/pytania_kontrolne.md): answers to the control questions of all seven labs.
- [`docs/sprawozdanie_materialy.md`](docs/sprawozdanie_materialy.md): results of Labs 03–07 required in
  "Do sprawozdania końcowego": tables, plots, hypotheses, interpretation. The mini-project is in section 11.
- Conclusions of single tasks are computed from the results, printed, and saved in `results.json`.

## 13. Tests

```bash
.local/venv/bin/python -m unittest discover -s tests -v
```
