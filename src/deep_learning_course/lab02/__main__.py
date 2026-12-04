"""Lab 02 console menu; use --task 1..7 or --task all to skip the menu."""

from deep_learning_course._menu import main as run_menu

TASKS = {
    "1": ("Perceptron Rosenblatta i XOR", "task01"),
    "2": ("Funkcje aktywacji i znikający gradient", "task02"),
    "3": ("MLP od zera: backprop i gradient check", "task03"),
    "4": ("MLP w Keras: Sequential i Functional API", "task04"),
    "5": ("MLP w PyTorch: pętla treningowa", "task05"),
    "6": ("Pojemność sieci: siatka architektur", "task06"),
    "7": ("Dodatkowe: MLP NumPy na spirali", "extra"),
}


def main(argv=None):
    run_menu("02", TASKS, __doc__, argv)


if __name__ == "__main__":
    main()
