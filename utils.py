# utils.py
from pathlib import Path
import csv
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def ensure_dir(path: str):
    """
    Create a directory if it does not exist.
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    """
    Set random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For reproducibility.
    # Setting benchmark=False may slightly reduce speed but improves determinism.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_cuda_device():
    """
    GPU training is required in this exercise.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. This assignment code is designed for GPU execution."
        )

    return torch.device("cuda")


def create_dataloaders(
    data_dir: str,
    batch_size: int,
    num_workers: int
):
    """
    Create MNIST train/test DataLoaders.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    common_loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True
    }

    if num_workers > 0:
        common_loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **common_loader_kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_loader_kwargs
    )

    return train_loader, test_loader


def count_trainable_parameters(model: torch.nn.Module):
    """
    Count trainable model parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device
):
    """
    Train the model for one epoch.
    """
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    start_time = time.time()

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_time = time.time() - start_time
    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy, epoch_time


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    test_loader: DataLoader,
    criterion,
    device: torch.device
):
    """
    Evaluate the model on the test dataset.
    """
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def save_training_log(
    output_dir: str,
    history: list
):
    """
    Save epoch-wise training logs as CSV.
    """
    save_path = Path(output_dir) / "training_log.csv"

    with open(save_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "test_loss",
            "test_accuracy",
            "epoch_time_sec"
        ])

        for row in history:
            writer.writerow(row)


def save_checkpoint(
    output_dir: str,
    model: torch.nn.Module,
    epoch: int,
    test_accuracy: float,
    model_config: dict
):
    """
    Save the best model checkpoint.
    """
    save_path = Path(output_dir) / "best_model.pth"

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "test_accuracy": test_accuracy,
        "model_config": model_config
    }

    torch.save(checkpoint, save_path)
