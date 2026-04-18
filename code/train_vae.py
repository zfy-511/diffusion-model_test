import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import random
import torch
from dataset import AFHQDataModule, get_data_iterator, tensor_to_pil_image
from tqdm import tqdm
from utils import get_current_time, save_config
from vae import VAE


def create_result_dir(root="results"):
    save_dir = Path(root) / f"vae-{get_current_time()}"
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


def save_training_snapshot(model, save_dir, step, losses, latent_dim, image_resolution):
    plt.plot(losses)
    plt.savefig(save_dir / "loss.png")
    plt.close()

    model.eval()
    with torch.no_grad():
        samples = model.sample(4, next(model.parameters()).device, temperature=0.8)
    for index, image in enumerate(tensor_to_pil_image(samples)):
        image.save(save_dir / f"step={step}-{index}.png")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "latent_dim": latent_dim,
            "image_resolution": image_resolution,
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

    model = VAE(image_resolution=config["image_resolution"], latent_dim=config["latent_dim"]).to(config["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    step = 0
    losses = []
    recon_losses = []
    kl_losses = []
    model.train()
    with tqdm(initial=step, total=config["train_num_steps"]) as pbar:
        while step < config["train_num_steps"]:
            if step % config["log_interval"] == 0:
                save_training_snapshot(
                    model,
                    save_dir,
                    step,
                    losses,
                    latent_dim=config["latent_dim"],
                    image_resolution=config["image_resolution"],
                )
                model.train()

            img, _ = next(train_it)
            img = img.to(config["device"])

            recon, mu, logvar = model(img)
            if config["beta_warmup_steps"] > 0:
                warmup_ratio = min(step / config["beta_warmup_steps"], 1.0)
            else:
                warmup_ratio = 1.0
            cur_beta = config["beta_min"] + (config["beta_max"] - config["beta_min"]) * warmup_ratio

            loss, recon_loss, kl = model.loss_function(
                img,
                recon,
                mu,
                logvar,
                beta=cur_beta,
                recon_loss_type=config["recon_loss_type"],
                recon_mix_alpha=config["recon_mix_alpha"],
            )
            pbar.set_description(
                f"Loss: {loss.item():.4f} | Recon: {recon_loss.item():.4f} | KL: {kl.item():.4f} | beta: {cur_beta:.4f}"
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            recon_losses.append(recon_loss.item())
            kl_losses.append(kl.item())

            step += 1
            pbar.update(1)

    save_training_snapshot(
        model,
        save_dir,
        step,
        losses,
        latent_dim=config["latent_dim"],
        image_resolution=config["image_resolution"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--train_num_steps", type=int, default=100000)
    parser.add_argument("--log_interval", type=int, default=200)
    parser.add_argument("--max_num_images_per_cat", type=int, default=3000)
    parser.add_argument("--image_resolution", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--beta_min", type=float, default=0.0)
    parser.add_argument("--beta_max", type=float, default=0.1)
    parser.add_argument("--beta_warmup_steps", type=int, default=20000)
    parser.add_argument("--recon_loss_type", type=str, default="mix", choices=["mse", "l1", "mix"])
    parser.add_argument("--recon_mix_alpha", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=63)

    args = parser.parse_args()
    main(args)
