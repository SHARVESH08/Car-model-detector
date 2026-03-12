# dataset.py

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from transforms import train_transforms, test_transforms


def get_dataloaders():

    train_path = r"C:\VIT Stuff\SEM-4\FoDS\Project\Dataset\train"
    test_path  = r"C:\VIT Stuff\SEM-4\FoDS\Project\Dataset\test"

    train_dataset = ImageFolder(train_path, transform=train_transforms)
    test_dataset  = ImageFolder(test_path, transform=test_transforms)

    print("Total classes:", len(train_dataset.classes))
    print("Total train images:", len(train_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader, len(train_dataset.classes)
