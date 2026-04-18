import argparse
from pathlib import Path

import numpy as np
import torch
from builders import clone_scheduler_for_inference
from dataset import tensor_to_pil_image
from diffusion import DiffusionModule


def sample_class_labels(network, batch_size, device):
    num_classes = network.class_embedding.num_embeddings - 1
    return torch.randint(1, num_classes + 1, (batch_size,), device=device)


def save_batch_samples(samples, save_dir, start_index):
    for offset, image in enumerate(tensor_to_pil_image(samples)):
        sample_index = start_index + offset
        image.save(save_dir / f"{sample_index}.png")
        print(f"Saved the {sample_index}-th image.")


def main(args):
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)

    device = f"cuda:{args.gpu}"

    ddpm = DiffusionModule(None, None)
    ddpm.load(args.ckpt_path)
    ddpm.eval()
    ddpm = ddpm.to(device)
    ddpm.var_scheduler = clone_scheduler_for_inference(ddpm.var_scheduler).to(device)

    total_num_samples = 500
    num_batches = int(np.ceil(total_num_samples / args.batch_size))

    for i in range(num_batches):
        sidx = i * args.batch_size
        eidx = min(sidx + args.batch_size, total_num_samples)
        B = eidx - sidx

        if args.use_cfg:  # Enable CFG sampling
            assert ddpm.network.use_cfg, f"The model was not trained to support CFG."
            samples = ddpm.sample(
                B,
                class_label=sample_class_labels(ddpm.network, B, device),
                guidance_scale=args.cfg_scale,
            )
        else:
            samples = ddpm.sample(B)
        save_batch_samples(samples, save_dir, sidx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ckpt_path", type=str)
    parser.add_argument("--save_dir", type=str)
    parser.add_argument("--use_cfg", action="store_true")
    parser.add_argument("--sample_method", type=str, default="ddpm")
    parser.add_argument("--cfg_scale", type=float, default=7.5)

    args = parser.parse_args()
    main(args)
