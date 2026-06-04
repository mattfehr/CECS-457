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
from torch import nn
import torch.nn.functional as F 
import time

def get_dataset(root: Path) -> datasets.CIFAR10:
    """
    Returns the CIFAR-10 training set.

    The first time you run this, it will download the dataset to `root`.
    """
    root.mkdir(parents=True, exist_ok=True)
    return datasets.CIFAR10(root=str(root), train=True, download=False, transform=transforms.ToTensor())


def pil_to_tensor(pil_img) -> torch.Tensor:
    """
    Convert a PIL image (RGB) to a torch.Tensor with shape (3, H, W). Cipher is 32x32 pixels with 3 channels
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


def image_tensor_to_vector(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    TODO: Convert an image tensor of shape (3, H, W) into a 1D vector of shape (3*H*W,).

    Hints:
    - `img_tensor.flatten()` returns a 1D tensor
    - Keep the order consistent so that reshaping back recovers the original
    """
    return img_tensor.flatten()

def main() -> None:
    data_root = Path(__file__).resolve().parent / "data"
    dataset = get_dataset(data_root)

    index = 0
    pil_img, label = dataset[index]

    # no dataloader
    # img_tensor = pil_to_tensor(pil_img)
    # img_tensor_with_batch = img_tensor.unsqueeze(0) #add a dummy dimension in first spot
    # print(img_tensor.size())
    # l = nn.Conv2d(3, 3, kernel_size = 3, stride=2, padding=1)
    # output = l(img_tensor_with_batch)

    # print(f"Output tensor shape: {output.shape}")
    # print(f"Image tensor shape: {img_tensor_with_batch.shape}")
    # exit()


    # show_tensor_image(img_tensor, title=f"CIFAR-10 — {class_name}")

    # using dataloader
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)

    # images, labels = next(iter(data_loader))
    # print(f"Batch of images shape: {images.shape}")

    # l = nn.Conv2d(3, 3, kernel_size = 3, stride=2, padding=1)
    # output = l(images)

    # print(f"Output tensor shape: {output.shape}")
    # print(f"Images tensor shape: {images.shape}")
    # exit()

    #edit architecture so its a reasonable loss of dimensions per layers (images are 32x32 not 28x28)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 32, kernel_size=5)
            self.pool1 = nn.MaxPool2d(kernel_size=3, stride=3)
            self.relu1 = nn.ReLU()   
            self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.relu2 = nn.ReLU() 
            self.fc1 = nn.Linear(256, 200)
            self.relu3 = nn.ReLU() 
            self.fc2 = nn.Linear(200, 10)
        
        def forward(self, x):
            #print(f"Starter input shape: {x.shape}")
            o1 = self.conv1(x)
            #print(f"Conv 1 output shape: {o1.shape}")
            o1 = self.pool1(o1)
            #print(f"Max pool 1 output shape: {o1.shape}")
            o1 = self.relu1(o1)
            #print(f"Relu 1 output shape: {o1.shape}")
            o2 = self.conv2(o1)
            #print(f"Conv 2 output shape: {o2.shape}")
            o2 = self.pool2(o2)
            #print(f"Max pool 2 output shape: {o2.shape}")
            o2 = self.relu2(o2)
            #print(f"Relu 2 output shape: {o2.shape}")   #(64 x 2 x 2)  still flattens to 256
            flat = o2.view(-1, 256)
            #print(f"Flattening shape: {flat.shape}")
            o3 = self.fc1(flat)
            #print(f"Full connected Dense Layer 1 output shape: {o3.shape}")
            o3 = self.relu3(o3)
            #print(f"Relu 3 output shape: {o3.shape}")
            o4 = self.fc2(o3)
            return o4
        
    
    myCNN = Net()
    images, labels = next(iter(data_loader))
    outputs = myCNN(images)
    #print(outputs.shape)

    # 3/6/26
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    myCNN = Net().to(device)  
    optimizer = torch.optim.Adam(myCNN.parameters(), lr=0.001) #doesnt have to be all parameters, you can select certain layers
    lossFunction = nn.CrossEntropyLoss()

    start_time = time.time()
    for epoch in range(10):
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()   #gradients accumulate by default so reset to 0 so only current batches errors are considered
            outputs = myCNN(images)
            loss = lossFunction(outputs, labels)
            loss.backward() #does backpropogation to find the gradients for each weight
            optimizer.step() #update weights with backward pass calculations
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
    total_time = start_time - time.time()
    print(f"Total time: {total_time/60:.2f} minutes")

if __name__ == "__main__":
    main()
