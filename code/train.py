import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from builders import build_diffusion_model
from dataset import AFHQDataModule, get_data_iterator, tensor_to_pil_image
from dotmap import DotMap
from pytorch_lightning import seed_everything
from tqdm import tqdm
from utils import create_result_dir, save_config


def build_data_module(config):
    return AFHQDataModule(
        "./data",
        batch_size=config.batch_size,
        num_workers=4,
        max_num_images_per_cat=config.max_num_images_per_cat,
        image_resolution=config.image_resolution,
    )


def build_optimizer(diffusion_model, warmup_steps):
    optimizer = torch.optim.Adam(diffusion_model.network.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: min((step + 1) / warmup_steps, 1.0)
    )
    return optimizer, scheduler


def save_training_snapshot(diffusion_model, save_dir, step, losses):
    plt.plot(losses)
    plt.savefig(save_dir / "loss.png")
    plt.close()

    samples = diffusion_model.sample(4, return_traj=False)
    for index, image in enumerate(tensor_to_pil_image(samples)):
        image.save(save_dir / f"step={step}-{index}.png")

    diffusion_model.save(save_dir / "last.ckpt")


def main(args):
    """config"""
    config = DotMap()
    config.update(vars(args))
    config.device = f"cuda:{args.gpu}"

    save_dir = create_result_dir(args.use_cfg, args.sample_method)
    print(f"save_dir: {save_dir}")

    seed_everything(config.seed)
    save_config(config, save_dir)

    ds_module = build_data_module(config)

    train_dl = ds_module.train_dataloader()
    train_it = get_data_iterator(train_dl)

    ddpm = build_diffusion_model(
        num_train_timesteps=config.num_diffusion_train_timesteps,
        beta_1=config.beta_1,
        beta_T=config.beta_T,
        image_resolution=config.image_resolution,
        use_cfg=args.use_cfg,
        cfg_dropout=args.cfg_dropout,
        num_classes=getattr(ds_module, "num_classes", None),
    )
    ddpm = ddpm.to(config.device)

    optimizer, scheduler = build_optimizer(ddpm, config.warmup_steps)

    step = 0
    losses = []
    with tqdm(initial=step, total=config.train_num_steps) as pbar:
        while step < config.train_num_steps:
            if step % config.log_interval == 0:
                ddpm.eval()
                save_training_snapshot(ddpm, save_dir, step, losses)
                ddpm.train()

            img, label = next(train_it)
            img, label = img.to(config.device), label.to(config.device)
            if args.use_cfg:  # Conditional, CFG training
                loss = ddpm.get_loss(img, class_label=label)
            else:  # Unconditional training
                loss = ddpm.get_loss(img)
            pbar.set_description(f"Loss: {loss.item():.4f}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

            step += 1
            pbar.update(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--train_num_steps",
        type=int,
        default=100000,
        help="the number of model training steps.",
    )
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--log_interval", type=int, default=200)
    parser.add_argument(
        "--max_num_images_per_cat",
        type=int,
        default=3000,
        help="max number of images per category for AFHQ dataset",
    )
    parser.add_argument(
        "--num_diffusion_train_timesteps",
        type=int,
        default=1000,
        help="diffusion Markov chain num steps",
    )
    parser.add_argument("--beta_1", type=float, default=1e-4)
    parser.add_argument("--beta_T", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=63)
    parser.add_argument("--image_resolution", type=int, default=64)
    parser.add_argument("--sample_method", type=str, default="ddpm")
    parser.add_argument("--use_cfg", action="store_true")
    parser.add_argument("--cfg_dropout", type=float, default=0.1)
    args = parser.parse_args()
    main(args)
