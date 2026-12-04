# Deep Learning Course


Python 3.12, Ubuntu on WSL2, NVIDIA GPU, PyCharm Pro.

Run in Ubuntu from the project directory:

```bash
sudo apt install python3.12-venv python3-tk
python3 -m venv .local/venv
.local/venv/bin/python -m pip install -r requirements.txt
.local/venv/bin/python -m pip install --no-deps -e .
.local/venv/bin/python -m deep_learning_course.environment
```

In PyCharm, select **Add Interpreter → On WSL → Ubuntu → Existing** and
choose `/mnt/d/Github/Deep-Learning-Course/.local/venv/bin/python`.

Code: `src/deep_learning_course/`. Original materials: `Lessons/` (local).
Datasets: `data/`. Generated results: `outputs/`.

Lab 01 console menu (tasks 1–6, extra task, all tasks, exit):

```bash
.local/venv/bin/python -m deep_learning_course.lab01
.local/venv/bin/python -m unittest discover -s tests -v
```

Use `--fast` for reduced data/epochs or `--show` to display plots.
Use `--task 3` or `--task all` to run once without the menu.
In PyCharm run module `deep_learning_course.lab01` without arguments for the menu.
Code: `task01.py`–`task06.py`, `extra.py`; shared data/plotting: `_shared.py`.
Plots and results are saved to `outputs/lab01/task01/`, etc.

The original mini-batch `lr=0.05` diverges on the full dataset. Results preserve
that observation and add a comparison using a conservative training-data bound.

Labs 02–04 use the same console menu (tasks 1–6, 7 extra task, 8 all, 0 exit):

```bash
.local/venv/bin/python -m deep_learning_course.lab02   # perceptron, MLP, NumPy/Keras/PyTorch
.local/venv/bin/python -m deep_learning_course.lab03   # Keras: classification, regression, regularization
.local/venv/bin/python -m deep_learning_course.lab04   # CNN, ResNet, transfer learning
```

In PyCharm use the run configurations `Lab 02`–`Lab 04` (and `(szybko)` variants with
`--fast`), or run `src/deep_learning_course/labXX/__main__.py`. `--fast` writes to
`outputs/labXX-fast/`. Keras datasets and MobileNetV2 weights are cached in `data/keras/`.
Lab 04 tasks 5 and 7 reuse the models saved by task 3 (trained automatically if missing);
the final table of task 6 reads the results of tasks 3 and 4.
