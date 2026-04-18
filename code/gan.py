from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn

from utils import tensor_to_pil_image


class Generator(nn.Module):
	"""DCGAN-style generator for 64x64 RGB images."""

	def __init__(self, latent_dim: int = 128):
		super().__init__()
		self.latent_dim = latent_dim
		self.net = nn.Sequential(
			nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
			nn.BatchNorm2d(512),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
			nn.BatchNorm2d(256),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
			nn.BatchNorm2d(128),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
			nn.BatchNorm2d(64),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
			nn.Tanh(),
		)

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		return self.net(z)

	def sample(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
		z = torch.randn(batch_size, self.latent_dim, 1, 1, device=device)
		return self(z)


class Discriminator(nn.Module):
	"""DCGAN-style discriminator."""

	def __init__(self):
		super().__init__()
		self.net = nn.Sequential(
			nn.Conv2d(3, 64, 4, 2, 1, bias=False),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(64, 128, 4, 2, 1, bias=False),
			nn.BatchNorm2d(128),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(128, 256, 4, 2, 1, bias=False),
			nn.BatchNorm2d(256),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(256, 512, 4, 2, 1, bias=False),
			nn.BatchNorm2d(512),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(512, 1, 4, 1, 0, bias=False),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		logits = self.net(x).view(-1)
		return logits


def train_gan(
	generator: Generator,
	discriminator: Discriminator,
	dataloader,
	device: torch.device | str,
	num_steps: int = 100000,
	lr: float = 2e-4,
	betas: Tuple[float, float] = (0.5, 0.999),
):
	"""Minimal GAN training loop with BCEWithLogits loss."""
	generator.to(device).train()
	discriminator.to(device).train()

	opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=betas)
	opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=betas)
	criterion = nn.BCEWithLogitsLoss()

	g_losses: List[float] = []
	d_losses: List[float] = []

	data_iter = iter(dataloader)
	for _ in range(num_steps):
		try:
			real, _ = next(data_iter)
		except StopIteration:
			data_iter = iter(dataloader)
			real, _ = next(data_iter)

		real = real.to(device)
		bsz = real.size(0)

		# Train D
		fake = generator.sample(bsz, device).detach()
		d_real = discriminator(real)
		d_fake = discriminator(fake)
		d_loss_real = criterion(d_real, torch.ones_like(d_real))
		d_loss_fake = criterion(d_fake, torch.zeros_like(d_fake))
		d_loss = 0.5 * (d_loss_real + d_loss_fake)

		opt_d.zero_grad()
		d_loss.backward()
		opt_d.step()

		# Train G
		fake = generator.sample(bsz, device)
		g_logits = discriminator(fake)
		g_loss = criterion(g_logits, torch.ones_like(g_logits))

		opt_g.zero_grad()
		g_loss.backward()
		opt_g.step()

		g_losses.append(g_loss.item())
		d_losses.append(d_loss.item())

	return g_losses, d_losses


@torch.no_grad()
def save_gan_samples(generator: Generator, save_dir: str | Path, n_samples: int, batch_size: int = 64):
	save_dir = Path(save_dir)
	save_dir.mkdir(parents=True, exist_ok=True)

	generator.eval()
	device = next(generator.parameters()).device

	saved = 0
	while saved < n_samples:
		cur_bs = min(batch_size, n_samples - saved)
		samples = generator.sample(cur_bs, device)
		images = tensor_to_pil_image(samples)
		for image in images:
			image.save(save_dir / f"{saved}.png")
			saved += 1

