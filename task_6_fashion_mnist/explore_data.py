from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def main():
    print("Loading Fashion-MNIST dataset...", flush=True)

    dataset = fetch_openml(
        data_id=40996,
        as_frame=False,
    )

    X = dataset.data
    y = dataset.target.astype(int)

    print("Dataset loaded successfully!")

    print("\nSamples:", X.shape[0])
    print("Features:", X.shape[1])
    print("Image dimensions: 28 x 28")
    print("Classes:", len(np.unique(y)))

    print("\nPixel value range:")
    print("Minimum:", X.min())
    print("Maximum:", X.max())

    print("\nClass distribution:")
    classes, counts = np.unique(y, return_counts=True)

    for class_id, count in zip(classes, counts):
        print(f"{CLASS_NAMES[class_id]}: {count}")

    fig, axes = plt.subplots(3, 4, figsize=(9, 7))

    for i, ax in enumerate(axes.flat):
        image = X[i].reshape(28, 28)

        ax.imshow(image, cmap="gray")
        ax.set_title(CLASS_NAMES[y[i]])
        ax.axis("off")

    fig.suptitle("Fashion-MNIST - Sample Images")
    fig.tight_layout()

    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(
        output_dir / "sample_images.png",
        dpi=150,
    )

    plt.close(fig)

    print(f"\nFigure saved in: {output_dir}")


if __name__ == "__main__":
    main()
