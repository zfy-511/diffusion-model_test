import argparse
from pathlib import Path

import numpy as np
import torch
from dataset import tensor_to_pil_image
from vae import VAE


def save_batch_samples(samples, save_dir, start_index):
    for offset, image in enumerate(tensor_to_pil_image(samples)):
        sample_index = start_index + offset
        image.save(save_dir / f"{sample_index}.png")
        print(f"Saved the {sample_index}-th image.")


def main(args):
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)

    device = f"cuda:{args.gpu}"
    ckpt = torch.load(args.ckpt_path, map_location="cpu")

    model = VAE(
        image_resolution=ckpt.get("image_resolution", 64),
        latent_dim=ckpt.get("latent_dim", 256),
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    total_num_samples = 500
    num_batches = int(np.ceil(total_num_samples / args.batch_size))

    for i in range(num_batches):
        sidx = i * args.batch_size
        eidx = min(sidx + args.batch_size, total_num_samples)
        bsz = eidx - sidx
        with torch.no_grad():
            samples = model.sample(bsz, device, temperature=args.temperature)
        save_batch_samples(samples, save_dir, sidx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ckpt_path", type=str)
    parser.add_argument("--save_dir", type=str)
    parser.add_argument("--temperature", type=float, default=0.85)

    args = parser.parse_args()
    main(args)
