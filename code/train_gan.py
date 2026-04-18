import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import random
import torch
import torch.nn as nn
from dataset import AFHQDataModule, get_data_iterator, tensor_to_pil_image
from gan import Discriminator, Generator
from tqdm import tqdm
from utils import get_current_time, save_config


def create_result_dir(root="results"):
    save_dir = Path(root) / f"gan-{get_current_time()}"
    save_dir.mkdir(exist_ok=True, parents=True)
    return save_dir


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_data_module(config):
    return AFHQDataModule(
        "./data",
        batch_size=config["batch_size"],
        num_workers=4,
        max_num_images_per_cat=config["max_num_images_per_cat"],
        image_resolution=config["image_resolution"],
    )


def save_training_snapshot(generator, discriminator, save_dir, step, g_losses, d_losses, latent_dim):
    if len(g_losses) > 0:
        plt.plot(g_losses, label="G")
        plt.plot(d_losses, label="D")
        plt.legend()
        plt.savefig(save_dir / "loss.png")
        plt.close()

    generator.eval()
    with torch.no_grad():
        samples = generator.sample(4, next(generator.parameters()).device)
    for index, image in enumerate(tensor_to_pil_image(samples)):
        image.save(save_dir / f"step={step}-{index}.png")

    torch.save(
        {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "latent_dim": latent_dim,
        },
        save_dir / "last.ckpt",
    )


def main(args):
    config = vars(args).copy()
    config["device"] = f"cuda:{args.gpu}"

    save_dir = create_result_dir()
    print(f"save_dir: {save_dir}")

    set_seed(config["seed"])
    save_config(config, save_dir)

    ds_module = build_data_module(config)
    train_dl = ds_module.train_dataloader()
    train_it = get_data_iterator(train_dl)

    generator = Generator(latent_dim=config["latent_dim"]).to(config["device"])
    discriminator = Discriminator().to(config["device"])

    opt_g = torch.optim.Adam(generator.parameters(), lr=config["lr"], betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=config["lr"], betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()

    step = 0
    g_losses, d_losses = [], []
    generator.train()
    discriminator.train()

    with tqdm(initial=step, total=config["train_num_steps"]) as pbar:
        while step < config["train_num_steps"]:
            if step % config["log_interval"] == 0:
                save_training_snapshot(
                    generator,
                    discriminator,
                    save_dir,
                    step,
                    g_losses,
                    d_losses,
                    latent_dim=config["latent_dim"],
                )
                generator.train()
                discriminator.train()

            real, _ = next(train_it)
            real = real.to(config["device"])
            bsz = real.shape[0]

            # Train D
            fake = generator.sample(bsz, config["device"]).detach()
            d_real = discriminator(real)
            d_fake = discriminator(fake)
            d_loss_real = criterion(d_real, torch.ones_like(d_real))
            d_loss_fake = criterion(d_fake, torch.zeros_like(d_fake))
            d_loss = 0.5 * (d_loss_real + d_loss_fake)

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # Train G
            fake = generator.sample(bsz, config["device"])
            g_logits = discriminator(fake)
            g_loss = criterion(g_logits, torch.ones_like(g_logits))

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
            pbar.set_description(f"G: {g_loss.item():.4f}, D: {d_loss.item():.4f}")

            step += 1
            pbar.update(1)

    save_training_snapshot(
        generator,
        discriminator,
        save_dir,
        step,
        g_losses,
        d_losses,
        latent_dim=config["latent_dim"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--train_num_steps", type=int, default=100000)
    parser.add_argument("--log_interval", type=int, default=200)
    parser.add_argument("--max_num_images_per_cat", type=int, default=3000)
    parser.add_argument("--image_resolution", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=63)

    args = parser.parse_args()
    main(args)
