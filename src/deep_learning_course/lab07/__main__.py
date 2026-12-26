"""Lab 07 console menu; use --task 1..7 or --task all to skip the menu."""

from deep_learning_course._menu import main as run_menu

TASKS = {
    "1": ("VAE: próbkowanie, strata i przestrzeń latentna", "task01"),
    "2": ("Interpolacja: piksele vs latent VAE", "task02"),
    "3": ("Wpływ wagi KL (beta)", "task03"),
    "4": ("DCGAN w Keras", "task04"),
    "5": ("Interpolacja GAN, mode collapse i najbliżsi sąsiedzi", "task05"),
    "6": ("GAN w PyTorch", "task06"),
    "7": ("Dodatkowe: FID-lite", "extra"),
}


def main(argv=None):
    run_menu("07", TASKS, __doc__, argv)


if __name__ == "__main__":
    main()
