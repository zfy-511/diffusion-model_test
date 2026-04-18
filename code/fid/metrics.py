import os
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

try:
    from .data import get_eval_loader
    from .inception import InceptionV3
except ImportError:
    from data import get_eval_loader
    from inception import InceptionV3

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x


def frechet_distance(mu, cov, mu2, cov2):
    cc, _ = linalg.sqrtm(np.dot(cov, cov2), disp=False)
    dist = np.sum((mu - mu2) ** 2) + np.trace(cov + cov2 - 2 * cc)
    return np.real(dist)


def load_inception_model(device):
    inception = InceptionV3(for_train=False)
    current_dir = Path(os.path.realpath(__file__)).parent
    ckpt = torch.load(current_dir / "afhq_inception_v3.ckpt", map_location="cpu")
    inception.load_state_dict(ckpt)
    return inception.eval().to(device)


def compute_activation_statistics(loader, inception, device):
    activations = []
    for batch in tqdm(loader, total=len(loader)):
        activations.append(inception(batch.to(device)))
    activations = torch.cat(activations, dim=0).cpu().detach().numpy()
    return np.mean(activations, axis=0), np.cov(activations, rowvar=False)


@torch.no_grad()
def calculate_fid_given_paths(paths, img_size=256, batch_size=64):
    print(f"Calculating FID given paths {paths[0]} and {paths[1]}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inception = load_inception_model(device)
    loaders = [get_eval_loader(path, img_size, batch_size) for path in paths]
    statistics = [
        compute_activation_statistics(loader, inception, device) for loader in loaders
    ]
    (mu_1, cov_1), (mu_2, cov_2) = statistics
    return frechet_distance(mu_1, cov_1, mu_2, cov_2)
