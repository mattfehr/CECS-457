#!/usr/bin/env python3
"""Single-file CVAE homework starter on Fashion-MNIST.

Students are given:
- the full encoder
- the reparameterization function
- the CVAE loss
- data loading / logging / checkpoint boilerplate

Students implement:
- decode(...)
- forward(...)
- train_one_epoch(...)
- save_class_conditioned_samples(...)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image


NUM_CLASSES = 10
IMAGE_SHAPE = (1, 28, 28)


import torch
from torch import nn
from torch.nn import functional as F

# Assuming IMAGE_SHAPE is defined elsewhere, e.g., (1, 28, 28) for Fashion-MNIST
IMAGE_SHAPE = (1, 28, 28)

class CVAE(nn.Module):
    """Convolutional Conditional Variational Autoencoder (CVAE) for 28x28 grayscale images."""

    def __init__(
        self,
        hidden_dim: int = 512,
        latent_dim: int = 16,     # The size of our compressed "bottleneck" distribution
        num_classes: int = 10,    # For conditioning: the number of possible labels (e.g., 0-9)
        base_channels: int = 32,
        cond_channels: int = 8,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.cond_channels = cond_channels

        # --- ENCODER SETUP ---
        # Because this is a *Conditional* VAE, the encoder needs to know what class it is looking at.
        # This embedding layer turns a class integer (e.g., '3') into a dense vector of size 8 (cond_channels).
        self.label_to_map = nn.Embedding(num_classes, cond_channels)
        
        # The convolutional encoder network. 
        # Note the input channels: 1 (for grayscale image) + cond_channels (for the embedded label).
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1 + cond_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Calculate the size of the tensor after the convolutions so we can pass it to a Linear layer.
        enc_flat_dim = (base_channels * 4) * 7 * 7
        
        self.encoder_fc = nn.Sequential(
            nn.Linear(enc_flat_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        
        # --- THE VAE SPLIT ---
        # Instead of outputting a single vector, a VAE outputs parameters for a distribution.
        # mu_head predicts the 'mean' (center) of the distribution.
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        # logvar_head predicts the 'log variance' (spread) of the distribution.
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

        # --- DECODER SETUP ---
        # The decoder takes the sampled latent vector (size: latent_dim) AND the requested class (size: num_classes).
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + num_classes, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, enc_flat_dim),
            nn.ReLU(inplace=True),
        )
        
        # The convolutional decoder (using ConvTranspose2d to upscale the image back to 28x28).
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=3, stride=1, padding=1), # Output is 1 channel (grayscale)
        )
        self._dec_channels = base_channels * 4

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compresses the image and its label into distribution parameters (mean and log-variance)."""
        # 1. Turn the 1D label 'y' into a 2D spatial map so it can be concatenated with the image.
        y_map = self.label_to_map(y).unsqueeze(-1).unsqueeze(-1)
        y_map = y_map.expand(-1, self.cond_channels, IMAGE_SHAPE[1], IMAGE_SHAPE[2])
        
        # 2. Stick the image and the label map together along the channel dimension.
        h = self.encoder_conv(torch.cat([x, y_map], dim=1))
        
        # 3. Flatten the spatial dimensions into a 1D vector and pass through the linear layer.
        h = self.encoder_fc(h.flatten(start_dim=1))
        
        # 4. Return the calculated mean and log-variance.
        return self.mu_head(h), self.logvar_head(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Samples a specific point 'z' from the distribution defined by mu and logvar."""
        # Convert log-variance to standard deviation using math: exp(0.5 * log(sigma^2)) = sigma
        std = torch.exp(0.5 * logvar)
        
        # Sample random noise (epsilon) from a standard normal distribution (mean 0, std 1)
        eps = torch.randn_like(std)
        
        # Shift the random noise by our mean (mu) and scale it by our standard deviation (std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Reconstructs the image from the sampled latent point 'z' and the label 'y'."""
        # 1. Convert the integer label 'y' into a one-hot vector (e.g., class 2 becomes [0, 0, 1, 0, ...])
        # .type_as(z) ensures the one-hot vector is a float tensor on the same device as z.
        y_one_hot = F.one_hot(y, self.num_classes).type_as(z)
        
        # 2. Glue the latent vector and the one-hot label together.
        combined = torch.cat([z, y_one_hot], dim=1)
        
        # 3. Pass through the linear decoder layers.
        decoded = self.decoder_fc(combined)
        
        # 4. Un-flatten the vector back into a 2D feature map shape (batch_size, channels, height, width).
        reshaped = decoded.reshape(-1, self._dec_channels, 7, 7)
        
        # 5. Pass through the transpose convolutions to rebuild the 28x28 image.
        decoded_conv = self.decoder_conv(reshaped)
        
        # 6. Flatten the final 2D image into a 1D sequence for easier loss calculation later.
        return decoded_conv.flatten(start_dim=1)


    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The main pipeline connecting all three steps."""
        # Step 1: Compress input into a distribution
        mu, logvar = self.encode(x, y)
        
        # Step 2: Sample a point from that distribution
        z = self.reparameterize(mu, logvar)
        
        # Step 3: Attempt to rebuild the original image from that sampled point
        logits = self.decode(z, y)
        
        # We must return mu and logvar as well, because they are needed to calculate the KL-Divergence loss.
        return logits, mu, logvar

def cvae_loss(
    logits: torch.Tensor,   # The raw, un-normalized output from the decoder (shape: batch_size, 784)
    x: torch.Tensor,        # The original input images (shape: batch_size, 1, 28, 28)
    mu: torch.Tensor,       # The predicted means from the encoder
    logvar: torch.Tensor,   # The predicted log-variances from the encoder
    beta: float = 1.0,      # A weight scalar for the KL divergence term
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Provided ELBO loss = reconstruction + beta * KL."""
    
    # 1. Flatten the Original Image
    # 'x' is a 2D image (batch, 1, 28, 28). The decoder outputs a flat 1D vector (batch, 784).
    # x.size(0) extracts the batch size. '-1' tells PyTorch to flatten everything else.
    x_flat = x.view(x.size(0), -1) 
    
    # 2. Calculate the Reconstruction Loss
    # We use Binary Cross Entropy (BCE) to compare the original image pixels with the decoded pixels.
    # Because Fashion-MNIST pixel values are between 0 and 1, BCE treats them like probabilities 
    # (e.g., a pixel value of 0.8 is an 80% chance of being "white").
    # `with_logits` is computationally safer because it applies the Sigmoid function and BCE in one math step.
    # `reduction="sum"` adds up the error for every single pixel in the entire batch.
    recon = F.binary_cross_entropy_with_logits(logits, x_flat, reduction="sum")
    
    # 3. Calculate the Kullback-Leibler (KL) Divergence
    # This mathematical formula measures how much the predicted distribution (mu, logvar) 
    # deviates from a standard normal distribution (mean=0, variance=1).
    # Breakdown of the math: logvar.exp() converts the log-variance back into standard variance (sigma^2).
    # The sum adds up this penalty across all dimensions of the latent space and the whole batch.
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # 4. Total Loss
    # Combine the two competing objectives. 
    # `beta` allows you to scale the KLD penalty up or down (used in Beta-VAEs).
    total = recon + beta * kld
    
    # Return all three so we can log and graph them separately during training
    return total, recon, kld


def train_one_epoch(
    model: CVAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
    log_every: int,
    limit_batches: int,
) -> dict[str, float]:
    """TODO: implement one epoch of training.

    Expected steps inside the batch loop:
    1. Move x and y to device.
    2. Zero gradients.
    3. Run the model forward pass.
    4. Compute cvae_loss(...).
    5. Backpropagate and optimizer.step().
    6. Accumulate total loss / recon / KLD and report averages.
    """
    model.train()
    total_loss = 0.0
    total_recon = 0.0
    total_kld = 0.0
    total_samples = 0

    for batch_idx, (x, y) in enumerate(loader):
        if limit_batches > 0 and batch_idx >= limit_batches:
            break

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits, mu, logvar = model(x, y)
        loss, recon, kld = cvae_loss(logits, x, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_kld += kld.item()
        total_recon += recon.item()
        total_samples += x.size(0)

    return {
        "loss_per_sample": total_loss / total_samples,
        "recon_per_sample": total_recon / total_samples,
        "kld_per_sample": total_kld / total_samples,
    }


@torch.no_grad()
def evaluate(
    model: CVAE,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    limit_batches: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_recon = 0.0
    total_kld = 0.0
    total_samples = 0

    for batch_idx, (x, y) in enumerate(loader):
        if limit_batches > 0 and batch_idx >= limit_batches:
            break

        x = x.to(device)
        y = y.to(device)
        logits, mu, logvar = model(x, y)
        loss, recon, kld = cvae_loss(logits, x, mu, logvar, beta=beta)

        batch_size = x.size(0)
        total_samples += batch_size
        total_loss += loss.item()
        total_recon += recon.item()
        total_kld += kld.item()

    return {
        "loss_per_sample": total_loss / total_samples,
        "recon_per_sample": total_recon / total_samples,
        "kld_per_sample": total_kld / total_samples,
    }


# The @torch.no_grad() decorator tells PyTorch: "We are just testing/generating right now. 
# Do not track gradients or build a computation graph." 
# This saves a massive amount of memory and makes generation much faster.
@torch.no_grad()
def save_class_conditioned_samples(
    model: CVAE,
    device: torch.device,
    out_path: Path,
    samples_per_class: int,
) -> None:
    """Sample from the decoder and save one grid image."""
    
    # 1. Build the Labels (The "Instructions")
    # This nested loop creates a flat list of labels organized by class.
    # If samples_per_class is 8, it creates: [0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2...]
    # We do this so the final saved image grid has one class per row, neatly organized.
    labels = []
    for i in range(10):
        for j in range(samples_per_class):
            labels.append(i)
            
    # Convert the python list into a PyTorch tensor and move it to the GPU/CPU.
    labels = torch.tensor(labels).to(device)
    
    # 2. Sample Z (The "Blank Canvas")
    # Notice we DO NOT use the encoder here. We bypass it entirely.
    # We just pull pure, unadulterated random noise from a standard normal distribution N(0, 1).
    # We generate enough random vectors for every sample we want to draw.
    z = torch.randn(10 * samples_per_class, model.latent_dim).to(device)
    
    # 3. Decode (The "Drawing Process")
    # This is where the magic of the Conditional VAE happens.
    # We pass the pure noise `z` (stylistic variations) AND the explicit `labels` (class instructions).
    # The decoder takes "random style #45" and applies it to "draw class 0 (T-shirt)".
    logits = model.decode(z, labels)
    
    # 4. Convert Logits to Probabilities (Pixel Intensities)
    # As discussed previously, the decoder outputs raw, un-squashed numbers (logits).
    # The Sigmoid function smoothly squashes every number to be strictly between 0.0 (black) and 1.0 (white).
    probs = torch.sigmoid(logits)
    
    # 5. Reshape and Save
    # The decoder output is a flat 1D array of 784 numbers.
    # We must reshape it back into a 2D image format: (Total_Images, Channels, Height, Width).
    images = probs.reshape(10 * samples_per_class, 1, 28, 28)
    
    # torchvision's save_image takes our massive batch of generated images and stitches them 
    # together into a single, beautiful PNG grid. `nrow=samples_per_class` ensures exactly one class per row.
    save_image(images, out_path, nrow=samples_per_class)

@torch.no_grad()
def save_reconstructions(
    model: CVAE,
    loader: DataLoader,
    device: torch.device,
    out_path: Path,
    num_items: int,
) -> None:
    model.eval()
    x, y = next(iter(loader))
    x = x[:num_items].to(device)
    y = y[:num_items].to(device)

    logits, _, _ = model(x, y)
    recon = torch.sigmoid(logits).view(-1, *IMAGE_SHAPE)

    comparison = torch.cat([x.cpu(), recon.cpu()], dim=0)
    grid = make_grid(comparison, nrow=num_items, padding=2, pad_value=1.0)
    save_image(grid, out_path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CVAE homework starter on Fashion-MNIST")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cvae_fashion_mnist_assignment"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--cond-channels", type=int, default=8)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda|cuda:0")
    parser.add_argument("--sample-cols", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--limit-train-batches",
        type=int,
        default=0,
        help="If > 0, only use this many train batches per epoch.",
    )
    parser.add_argument(
        "--limit-test-batches",
        type=int,
        default=0,
        help="If > 0, only use this many test batches during evaluation.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "images").mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()
    train_ds = datasets.FashionMNIST(root=args.data_dir, train=True, transform=transform, download=True)
    test_ds = datasets.FashionMNIST(root=args.data_dir, train=False, transform=transform, download=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = CVAE(
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
        cond_channels=args.cond_channels,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"Device: {device}")
    print(
        f"Train set: {len(train_ds)} images | Test set: {len(test_ds)} images | "
        f"Params: {sum(p.numel() for p in model.parameters()):,}"
    )

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            beta=args.beta,
            log_every=args.log_every,
            limit_batches=args.limit_train_batches,
        )
        test_stats = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            beta=args.beta,
            limit_batches=args.limit_test_batches,
        )

        print(
            "  train: "
            f"loss={train_stats['loss_per_sample']:.4f}, "
            f"recon={train_stats['recon_per_sample']:.4f}, "
            f"kld={train_stats['kld_per_sample']:.4f}"
        )
        print(
            "  test : "
            f"loss={test_stats['loss_per_sample']:.4f}, "
            f"recon={test_stats['recon_per_sample']:.4f}, "
            f"kld={test_stats['kld_per_sample']:.4f}"
        )

        sample_path = args.out_dir / "images" / f"samples_epoch_{epoch:02d}.png"
        save_class_conditioned_samples(
            model=model,
            device=device,
            out_path=sample_path,
            samples_per_class=args.sample_cols,
        )

    recon_path = args.out_dir / "images" / "reconstructions.png"
    save_reconstructions(
        model=model,
        loader=test_loader,
        device=device,
        out_path=recon_path,
        num_items=10,
    )

    ckpt_path = args.out_dir / "cvae_fashion_mnist_assignment.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": vars(args),
        },
        ckpt_path,
    )
    print(f"\nSaved checkpoint: {ckpt_path}")
    print(f"Saved images in: {args.out_dir / 'images'}")


if __name__ == "__main__":
    main()
