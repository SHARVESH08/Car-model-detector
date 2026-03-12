# utils.py

import torch


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()

    running_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Top-1
        _, predicted = outputs.max(1)
        correct_top1 += predicted.eq(labels).sum().item()

        # Top-5
        _, top5 = outputs.topk(5, dim=1)
        correct_top5 += sum([labels[i] in top5[i] for i in range(labels.size(0))])

        total += labels.size(0)

        if batch_idx % 1000 == 0:
            print(f"Batch {batch_idx}/{len(loader)}")

    top1 = 100 * correct_top1 / total
    top5 = 100 * correct_top5 / total

    return running_loss / len(loader), top1, top5


def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = outputs.max(1)
            correct_top1 += predicted.eq(labels).sum().item()

            _, top5 = outputs.topk(5, dim=1)
            correct_top5 += sum([labels[i] in top5[i] for i in range(labels.size(0))])

            total += labels.size(0)

    top1 = 100 * correct_top1 / total
    top5 = 100 * correct_top5 / total

    return running_loss / len(loader), top1, top5
