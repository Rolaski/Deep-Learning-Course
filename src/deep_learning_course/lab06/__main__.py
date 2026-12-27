"""Lab 06 console menu; use --task 1..7 or --task all to skip the menu."""

from deep_learning_course._menu import main as run_menu

TASKS = {
    "1": ("PCA, TruncatedSVD i LDA", "task01"),
    "2": ("Autoenkoder gęsty: latent 2 i 32", "task02"),
    "3": ("MSE w funkcji wymiaru i liniowy autoenkoder", "task03"),
    "4": ("Klasteryzacja k-means w różnych przestrzeniach", "task04"),
    "5": ("Autoenkoder odszumiający i konwolucyjny", "task05"),
    "6": ("Detekcja anomalii błędem rekonstrukcji", "task06"),
    "7": ("Dodatkowe: autoenkoder rzadki i klasy anomalii", "extra"),
}


def main(argv=None):
    run_menu("06", TASKS, __doc__, argv)


if __name__ == "__main__":
    main()
