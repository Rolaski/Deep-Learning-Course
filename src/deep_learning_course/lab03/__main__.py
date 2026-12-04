"""Lab 03 console menu; use --task 1..7 or --task all to skip the menu."""

from deep_learning_course._menu import main as run_menu

TASKS = {
    "1": ("Klasyfikacja Fashion-MNIST i analiza błędów", "task01"),
    "2": ("Regresja California Housing i baseline'y", "task02"),
    "3": ("Callbacki: EarlyStopping, Checkpoint, ReduceLR", "task03"),
    "4": ("Optymalizatory i learning rate", "task04"),
    "5": ("Przeuczenie i regularyzacja", "task05"),
    "6": ("Zapis i wczytanie modelu", "task06"),
    "7": ("Dodatkowe: własny callback i CosineDecay", "extra"),
}


def main(argv=None):
    run_menu("03", TASKS, __doc__, argv)


if __name__ == "__main__":
    main()
