import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import random
import torch
from dataset import AFHQDataModule, get_data_iterator, tensor_to_pil_image
from flow import RealNVP
from tqdm import tqdm
from utils import get_current_time, save_config


def create_result_dir(root="results"):
    save_dir = Path(root) / f"flow-{get_current_time()}"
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


def save_training_snapshot(model, save_dir, step, losses, flow_channels, flow_hidden_channels, num_flow_steps, num_levels, alpha, image_resolution):
    if len(losses) > 0:
        plt.plot(losses)
        plt.savefig(save_dir / "loss.png")
        plt.close()

    model.eval()
    with torch.no_grad():
        samples = model.sample(4, next(model.parameters()).device)
    for index, image in enumerate(tensor_to_pil_image(samples)):
        image.save(save_dir / f"step={step}-{index}.png")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "flow_channels": flow_channels,
            "flow_hidden_channels": flow_hidden_channels,
            "num_flow_steps": num_flow_steps,
            "num_levels": num_levels,
            "alpha": alpha,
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

    model = RealNVP(
        image_resolution=config["image_resolution"],
        channels=config["flow_channels"],
        hidden_channels=config["flow_hidden_channels"],
        num_steps=config["num_flow_steps"],
        num_levels=config["num_levels"],
        alpha=config["alpha"],
    ).to(config["device"])

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    step = 0
    losses = []
    model.train()

    with tqdm(initial=step, total=config["train_num_steps"]) as pbar:
        while step < config["train_num_steps"]:
            if step % config["log_interval"] == 0:
                save_training_snapshot(
                    model,
                    save_dir,
                    step,
                    losses,
                    flow_channels=config["flow_channels"],
                    flow_hidden_channels=config["flow_hidden_channels"],
                    num_flow_steps=config["num_flow_steps"],
                    num_levels=config["num_levels"],
                    alpha=config["alpha"],
                    image_resolution=config["image_resolution"],
                )
                model.train()

            img, _ = next(train_it)
            img = img.to(config["device"])

            # Uniform dequantization for continuous-density flow training.
            # Data is normalized to [-1, 1], with pixel step roughly 2/255.
            img = img + (torch.rand_like(img) - 0.5) * (2.0 / 255.0)
            img = img.clamp(-1.0, 1.0)

            loss = model.nll(img)
            pbar.set_description(f"NLL: {loss.item():.4f}")

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

            step += 1
            pbar.update(1)

    save_training_snapshot(
        model,
        save_dir,
        step,
        losses,
        flow_channels=config["flow_channels"],
        flow_hidden_channels=config["flow_hidden_channels"],
        num_flow_steps=config["num_flow_steps"],
        num_levels=config["num_levels"],
        alpha=config["alpha"],
        image_resolution=config["image_resolution"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--train_num_steps", type=int, default=100000)
    parser.add_argument("--log_interval", type=int, default=200)
    parser.add_argument("--max_num_images_per_cat", type=int, default=3000)
    parser.add_argument("--image_resolution", type=int, default=64)
    parser.add_argument("--flow_channels", type=int, default=3)
    parser.add_argument("--flow_hidden_channels", type=int, default=128)
    parser.add_argument("--num_flow_steps", type=int, default=8)
    parser.add_argument("--num_levels", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=63)

    args = parser.parse_args()
    main(args)
