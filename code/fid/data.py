from itertools import chain
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms


IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "JPG")


class ImagePathDataset(torch.utils.data.Dataset):
    def __init__(self, files, img_size):
        self.files = files
        self.transforms = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as source_image:
            image = source_image.convert("RGB")
        if self.transforms is not None:
            image = self.transforms(image)
        return image


def list_image_files(root):
    return sorted(
        chain.from_iterable(
            Path(root).rglob(f"*.{extension}") for extension in IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path),
    )


def get_eval_loader(path, img_size, batch_size, num_workers=4):
    dataset = ImagePathDataset(list_image_files(path), img_size)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
