import argparse
from pathlib import Path

import numpy as np
import torch
from dataset import tensor_to_pil_image
from flow import RealNVP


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

    model = RealNVP(
        image_resolution=ckpt.get("image_resolution", 64),
        channels=ckpt.get("flow_channels", 3),
        hidden_channels=ckpt.get("flow_hidden_channels", 128),
        num_steps=ckpt.get("num_flow_steps", 8),
        num_levels=ckpt.get("num_levels", 2),
        alpha=ckpt.get("alpha", 0.05),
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
            samples = model.sample(bsz, device)
        save_batch_samples(samples, save_dir, sidx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ckpt_path", type=str)
    parser.add_argument("--save_dir", type=str)

    args = parser.parse_args()
    main(args)
