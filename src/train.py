# train.py

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from model import get_model
from utils import train_one_epoch, evaluate


def main():

    device = torch.device("cpu")
    print("Using device:", device)

    train_loader, test_loader, num_classes = get_dataloaders()

    model = get_model(num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4
    )

    epochs = 6

    for epoch in range(epochs):

        print(f"\nEpoch {epoch+1}/{epochs}")

        train_loss, train_top1, train_top5 = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val_loss, val_top1, val_top5 = evaluate(
            model, test_loader, criterion, device
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Top1: {train_top1:.2f}% | Train Top5: {train_top5:.2f}%")
        print(f"Val Loss:   {val_loss:.4f}")
        print(f"Val Top1:   {val_top1:.2f}% | Val Top5:   {val_top5:.2f}%")
        print("-" * 60)

        torch.save(model.state_dict(), f"final_model_epoch_{epoch+1}.pth")

    print("Training completed.")


if __name__ == "__main__":
    main()
