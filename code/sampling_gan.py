import argparse
from pathlib import Path

import numpy as np
import torch
from dataset import tensor_to_pil_image
from gan import Generator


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

    generator = Generator(latent_dim=ckpt.get("latent_dim", 128))
    generator.load_state_dict(ckpt["generator"])
    generator = generator.to(device)
    generator.eval()

    total_num_samples = 500
    num_batches = int(np.ceil(total_num_samples / args.batch_size))

    for i in range(num_batches):
        sidx = i * args.batch_size
        eidx = min(sidx + args.batch_size, total_num_samples)
        bsz = eidx - sidx
        with torch.no_grad():
            samples = generator.sample(bsz, device)
        save_batch_samples(samples, save_dir, sidx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ckpt_path", type=str)
    parser.add_argument("--save_dir", type=str)

    args = parser.parse_args()
    main(args)
