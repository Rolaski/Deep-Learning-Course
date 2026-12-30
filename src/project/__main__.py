"""Mini-project console menu; use --task 1..2 or --task all to skip the menu."""

from deep_learning_course._menu import main as run_menu

TASKS = {
    "1": ("Weryfikacja hipotezy: kNN w latencie vs błąd rekonstrukcji", "task01"),
    "2": ("Usprawnienie: autoenkoder odszumiający", "task02"),
}


def main(argv=None):
    run_menu("project", TASKS, __doc__, argv)


if __name__ == "__main__":
    main()
