import json
from datetime import datetime
from itertools import chain
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image


IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "JPG")


def get_current_time():
    return datetime.now().strftime("%m-%d-%H%M%S")


def create_result_dir(use_cfg, sample_method, root="results"):
    prefix = "cfg_diffusion" if use_cfg else "diffusion"
    save_dir = Path(root) / f"{prefix}-{sample_method}-{get_current_time()}"
    save_dir.mkdir(exist_ok=True, parents=True)
    return save_dir


def save_config(config, save_dir):
    with open(save_dir / "config.json", "w") as file:
        json.dump(config, file, indent=2)


def list_image_files(root):
    return sorted(
        chain.from_iterable(
            Path(root).rglob(f"*.{extension}") for extension in IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path),
    )


def build_image_transform(image_resolution):
    return transforms.Compose(
        [
            transforms.Resize((image_resolution, image_resolution)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def tensor_to_pil_image(x: torch.Tensor, single_image=False):
    """
    x: [B,C,H,W]
    """
    if x.ndim == 3:
        x = x.unsqueeze(0)
        single_image = True

    x = (x * 0.5 + 0.5).clamp(0, 1).detach().cpu().permute(0, 2, 3, 1).numpy()
    images = (x * 255).round().astype("uint8")
    images = [Image.fromarray(image) for image in images]
    if single_image:
        return images[0]
    return images


def get_data_iterator(iterable):
    """Allows training with DataLoaders in a single infinite loop."""
    iterator = iter(iterable)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(iterable)
