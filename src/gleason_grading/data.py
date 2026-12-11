from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    Resize,
    ToTensor,
)

GRADE_TO_LABEL = {"NC": 0, "G3": 1, "G4": 2, "G5": 3}


def load_split(dataset_root, split_file):
    dataset_root = Path(dataset_root)
    df = pd.read_excel(dataset_root / "partition" / split_file)

    # G4C is a subtype of G4. Use the four target columns to assign labels.
    grades = df[list(GRADE_TO_LABEL.keys())].idxmax(axis=1)
    labels = grades.map(GRADE_TO_LABEL).tolist()

    img_folder = dataset_root / "images"
    images = [img_folder / image_name for image_name in df["image_name"]]

    return images, labels


class ImageDataset(Dataset):
    def __init__(self, images, labels, transformation):
        self.images = images
        self.labels = labels
        self.transform = transformation

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        with Image.open(img_path) as source:
            img = source.convert("RGB")
        img_transform = self.transform(img)

        # CrossEntropyLoss expects integer class labels.
        label = torch.tensor(label, dtype=torch.long)
        return img_transform, label


def make_transforms(mean, std):
    train_transform = Compose([
        Resize((384, 384)),
        RandomHorizontalFlip(),
        RandomVerticalFlip(),
        # Vary color to account for differences in staining.
        ColorJitter(0.1, 0.1, 0.1, 0.05),
        ToTensor(),
        Normalize(mean, std),
    ])

    eval_transform = Compose([
        Resize((384, 384)),
        ToTensor(),
        Normalize(mean, std),
    ])

    return train_transform, eval_transform