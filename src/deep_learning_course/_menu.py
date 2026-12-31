"""Console menu and task runner shared by Lab 02, later labs, and the mini-project."""

import argparse
import importlib
import json
import math
import os
from pathlib import Path

from deep_learning_course._paths import PROJECT_ROOT


def package_name(lab: str) -> str:
    """'06' -> 'lab06'; other names, such as 'project', are top-level packages in src/."""
    return f"lab{lab}" if lab.isdigit() else lab


def module_path(lab: str, module_name: str) -> str:
    parent = "deep_learning_course." if lab.isdigit() else ""
    return f"{parent}{package_name(lab)}.{module_name}"


def choose_task(lab: str, tasks: dict) -> str | None:
    all_choice = str(len(tasks) + 1)
    print(f"\n{f'Lab {lab}' if lab.isdigit() else 'Mini-projekt'} — wybierz zadanie:", flush=True)
    for number, (title, _) in tasks.items():
        print(f"{number}. {title}")
    print(f"{all_choice}. {'Całe laboratorium' if lab.isdigit() else 'Cały projekt'}\n0. Wyjście", flush=True)
    while True:
        try:
            choice = input(f"Wybór [0–{all_choice}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if choice == "0":
            return None
        if choice == all_choice:
            return "all"
        if choice in tasks:
            return choice
        print(f"Wpisz numer od 0 do {all_choice}.")


def jsonable(value):
    """Convert NumPy values to Python and nonfinite floats to None (reported as diverged)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _print_scalars(result: dict):
    for key, value in result.items():
        if isinstance(value, bool):
            print(f"{key}: {'tak' if value else 'nie'}")
        elif isinstance(value, (int, float)):
            print(f"{key}: {value:.6g}")


def run_tasks(lab, tasks, selection, output, fast=False, show=False, environment=None):
    if environment is None:
        print("Przygotowanie środowiska GPU...", flush=True)
        import matplotlib

        if not show:
            matplotlib.use("Agg")
        from deep_learning_course.environment import check_environment

        environment = check_environment()

    import keras
    import torch

    numbers = tasks if selection == "all" else [selection]
    results = {}
    for number in numbers:
        title, module_name = tasks[number]
        print(f"\nZadanie {number}: {title}", flush=True)
        keras.utils.set_random_seed(42)
        torch.manual_seed(42)
        module = importlib.import_module(module_path(lab, module_name))
        task_output = output / module_name
        task_output.mkdir(parents=True, exist_ok=True)
        result = jsonable(module.run(task_output, fast=fast, show=show))
        results[module_name] = result
        document = {"task": module_name, "fast": fast, "environment": environment, "results": result}
        (task_output / "results.json").write_text(
            json.dumps(document, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8"
        )
        _print_scalars(result)
        print(f"Wyniki: {task_output}", flush=True)
    if selection == "all":
        output.mkdir(parents=True, exist_ok=True)
        results.update(environment=environment, fast=fast)
        results = jsonable(results)
        (output / "results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8"
        )
    return environment


def main(lab: str, tasks: dict, description: str, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", choices=[*tasks, "all"], help="Run once without the menu.")
    parser.add_argument("--fast", action="store_true", default=os.environ.get("DL_FAST") == "1")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / f"outputs/{package_name(lab)}")
    args = parser.parse_args(argv)
    if args.fast and args.output == PROJECT_ROOT / f"outputs/{package_name(lab)}":
        args.output = PROJECT_ROOT / f"outputs/{package_name(lab)}-fast"
    if args.task is not None:
        run_tasks(lab, tasks, args.task, args.output, fast=args.fast, show=args.show)
        return
    environment = None
    while (selection := choose_task(lab, tasks)) is not None:
        environment = run_tasks(
            lab, tasks, selection, args.output, fast=args.fast, show=args.show, environment=environment
        )
