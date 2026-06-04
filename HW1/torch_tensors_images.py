"""
PyTorch — Tensors from Images (Starter)

Tasks:
1) Download/load CIFAR-10 using torchvision.datasets
2) Take ONE image (a PIL Image)
3) Convert it to a torch.Tensor of shape (3, H, W)
4) Display the tensor as an image to verify it looks correct
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms


def get_dataset(root: Path) -> datasets.CIFAR10:
    """
    Returns the CIFAR-10 training set.

    The first time you run this, it will download the dataset to `root`.
    """
    root.mkdir(parents=True, exist_ok=True)
    return datasets.CIFAR10(root=str(root), train=True, download=True, transform=None)


def pil_to_tensor(pil_img) -> torch.Tensor:
    """
    Convert a PIL image (RGB) to a torch.Tensor with shape (3, H, W).
    """
    to_tensor = transforms.ToTensor()  # float32 in [0, 1], shape (C, H, W)
    return to_tensor(pil_img)


def show_tensor_image(img_tensor: torch.Tensor, title: str, save_path: Path | None = None) -> None:
    """
    TODO: Display a (C, H, W) image tensor using matplotlib.

    Requirements:
    - img_tensor is a torch.Tensor with shape (3, H, W) and values in [0, 1]
    - matplotlib expects (H, W, C), so you must reorder dimensions before plotting

    Hints:
    - Use `img_tensor.permute(1, 2, 0)` to go from (C,H,W) -> (H,W,C)
    - Convert to numpy with `.detach().cpu().numpy()`
    """
    display_img = img_tensor.permute(1, 2, 0)
    display_img = display_img.detach().cpu().numpy()
    plt.figure(figsize=(4,4))
    plt.title(title)
    plt.imshow(display_img)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()
    return 
    raise NotImplementedError("TODO: implement show_tensor_image()")


def image_tensor_to_vector(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    TODO: Convert an image tensor of shape (3, H, W) into a 1D vector of shape (3*H*W,).

    Hints:
    - `img_tensor.flatten()` returns a 1D tensor
    - Keep the order consistent so that reshaping back recovers the original
    """
    return img_tensor.flatten()
    raise NotImplementedError("TODO: implement image_tensor_to_vector()")

def main() -> None:
    data_root = Path(__file__).resolve().parent / "data"
    dataset = get_dataset(data_root)

    index = 0
    pil_img, label = dataset[index]

    img_tensor = pil_to_tensor(pil_img)

    # Basic checks (do not remove)
    assert isinstance(img_tensor, torch.Tensor)
    assert img_tensor.ndim == 3, f"Expected a 3D tensor (C,H,W). Got shape={tuple(img_tensor.shape)}"
    assert img_tensor.shape[0] == 3, f"Expected 3 channels (RGB). Got shape={tuple(img_tensor.shape)}"

    class_name = dataset.classes[label] if hasattr(dataset, "classes") else str(label)
    # TODO: print the label (numeric + class name)
    print(f"Label: {label}, Class Name: {class_name}")
    # TODO: print the min and max values in the tensor
    print(f"Min: {img_tensor.min()}, Max: {img_tensor.max()}")

    # TODO: vectorize the image tensor and print the vector shape
    vec = image_tensor_to_vector(img_tensor)
    # TODO: Print the shape of vec
    print(f"Vector shape: {vec.shape}")
    # TODO: reshape vec back to the original image shape and verify it matches the original tensor
    C,H,W = img_tensor.shape
    rebuilt_tensor = vec.unflatten(0, (C,H,W))
    print(f"Matches orginal: {torch.equal(img_tensor, rebuilt_tensor)}")

    show_tensor_image(img_tensor, title=f"CIFAR-10 — {class_name}", save_path=f"figure{index}.png")

    # get multiple images and labels
    indices = [870, 23, 84, 1, 9]
    for i in indices:
        pil_img, label = dataset[i]
        img_tensor = pil_to_tensor(pil_img)
        class_name = dataset.classes[label] if hasattr(dataset, "classes") else str(label)
        show_tensor_image(img_tensor, title=f"CIFAR-10 — {label} + {class_name}", save_path=f"figure{i}.png")

if __name__ == "__main__":
    main()
