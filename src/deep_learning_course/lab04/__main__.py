"""Lab 04 console menu; use --task 1..7 or --task all to skip the menu."""

from deep_learning_course._menu import main as run_menu

TASKS = {
    "1": ("Splot ręcznie, wymiary i parametry", "task01"),
    "2": ("CNN vs MLP na Fashion-MNIST", "task02"),
    "3": ("CIFAR-10: baseline i CNN z BN, Dropout, augmentacją", "task03"),
    "4": ("Blok residualny i mini-ResNet", "task04"),
    "5": ("Filtry i mapy cech", "task05"),
    "6": ("Transfer learning MobileNetV2", "task06"),
    "7": ("Dodatkowe: Grad-CAM", "extra"),
}


def main(argv=None):
    run_menu("04", TASKS, __doc__, argv)


if __name__ == "__main__":
    main()
