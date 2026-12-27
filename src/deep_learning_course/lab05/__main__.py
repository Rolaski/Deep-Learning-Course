"""Lab 05 console menu; use --task 1..7 or --task all to skip the menu."""

from deep_learning_course._menu import main as run_menu

TASKS = {
    "1": ("Dataset, DataLoader, MLP i early stopping", "task01"),
    "2": ("Modele klasyczne, próg decyzyjny i kalibracja", "task02"),
    "3": ("Regresja California Housing i analiza reszt", "task03"),
    "4": ("Wyciek danych i poprawny pipeline", "task04"),
    "5": ("Walidacja krzyżowa i niepewność wyników", "task05"),
    "6": ("Permutation importance i random search", "task06"),
    "7": ("Dodatkowe: zagnieżdżona walidacja krzyżowa", "extra"),
}


def main(argv=None):
    run_menu("05", TASKS, __doc__, argv)


if __name__ == "__main__":
    main()
