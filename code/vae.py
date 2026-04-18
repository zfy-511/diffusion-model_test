from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import tensor_to_pil_image


class VAE(nn.Module):
	"""A simple convolutional VAE for 64x64 RGB images."""

	def __init__(self, image_resolution: int = 64, latent_dim: int = 256):
		super().__init__()
		assert image_resolution == 64, "This baseline VAE assumes 64x64 inputs."
		self.image_resolution = image_resolution
		self.latent_dim = latent_dim

		self.encoder = nn.Sequential(
			nn.Conv2d(3, 64, 4, 2, 1),
			nn.ReLU(inplace=True),
			nn.Conv2d(64, 128, 4, 2, 1),
			nn.BatchNorm2d(128),
			nn.ReLU(inplace=True),
			nn.Conv2d(128, 256, 4, 2, 1),
			nn.BatchNorm2d(256),
			nn.ReLU(inplace=True),
			nn.Conv2d(256, 512, 4, 2, 1),
			nn.BatchNorm2d(512),
			nn.ReLU(inplace=True),
		)

		self.to_mu = nn.Linear(512 * 4 * 4, latent_dim)
		self.to_logvar = nn.Linear(512 * 4 * 4, latent_dim)
		self.from_latent = nn.Linear(latent_dim, 512 * 4 * 4)

		self.decoder = nn.Sequential(
			nn.ConvTranspose2d(512, 256, 4, 2, 1),
			nn.BatchNorm2d(256),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(256, 128, 4, 2, 1),
			nn.BatchNorm2d(128),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(128, 64, 4, 2, 1),
			nn.BatchNorm2d(64),
			nn.ReLU(inplace=True),
			nn.ConvTranspose2d(64, 3, 4, 2, 1),
			nn.Tanh(),
		)

	def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
		h = self.encoder(x).flatten(start_dim=1)
		return self.to_mu(h), self.to_logvar(h)

	def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
		std = torch.exp(0.5 * logvar)
		eps = torch.randn_like(std)
		return mu + eps * std

	def decode(self, z: torch.Tensor) -> torch.Tensor:
		h = self.from_latent(z).view(z.size(0), 512, 4, 4)
		return self.decoder(h)

	def forward(self, x: torch.Tensor):
		mu, logvar = self.encode(x)
		z = self.reparameterize(mu, logvar)
		recon = self.decode(z)
		return recon, mu, logvar

	def loss_function(
		self,
		x: torch.Tensor,
		recon: torch.Tensor,
		mu: torch.Tensor,
		logvar: torch.Tensor,
		beta: float = 1.0,
		recon_loss_type: str = "l1",
		recon_mix_alpha: float = 0.8,
	) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		if recon_loss_type == "mse":
			recon_loss = F.mse_loss(recon, x, reduction="mean")
		elif recon_loss_type == "l1":
			recon_loss = F.l1_loss(recon, x, reduction="mean")
		elif recon_loss_type == "mix":
			recon_loss = recon_mix_alpha * F.l1_loss(recon, x, reduction="mean") + (1.0 - recon_mix_alpha) * F.mse_loss(recon, x, reduction="mean")
		else:
			raise ValueError(f"Unsupported recon_loss_type: {recon_loss_type}")
		kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
		loss = recon_loss + beta * kl
		return loss, recon_loss, kl

	@torch.no_grad()
	def sample(self, batch_size: int, device: torch.device | str, temperature: float = 1.0) -> torch.Tensor:
		z = torch.randn(batch_size, self.latent_dim, device=device) * temperature
		return self.decode(z)


def train_vae(
	model: VAE,
	dataloader,
	device: torch.device | str,
	num_steps: int = 100000,
	lr: float = 2e-4,
	beta: float = 1.0,
	recon_loss_type: str = "l1",
	recon_mix_alpha: float = 0.8,
):
	"""Minimal training loop that returns logged total losses."""
	model.train()
	model.to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)
	losses: List[float] = []

	data_iter = iter(dataloader)
	for _ in range(num_steps):
		try:
			x, _ = next(data_iter)
		except StopIteration:
			data_iter = iter(dataloader)
			x, _ = next(data_iter)

		x = x.to(device)
		recon, mu, logvar = model(x)
		loss, _, _ = model.loss_function(
			x,
			recon,
			mu,
			logvar,
			beta=beta,
			recon_loss_type=recon_loss_type,
			recon_mix_alpha=recon_mix_alpha,
		)

		optimizer.zero_grad()
		loss.backward()
		optimizer.step()

		losses.append(loss.item())

	return losses


@torch.no_grad()
def save_vae_samples(model: VAE, save_dir: str | Path, n_samples: int, batch_size: int = 64):
	save_dir = Path(save_dir)
	save_dir.mkdir(parents=True, exist_ok=True)
	model.eval()
	device = next(model.parameters()).device

	saved = 0
	while saved < n_samples:
		cur_bs = min(batch_size, n_samples - saved)
		samples = model.sample(cur_bs, device)
		images = tensor_to_pil_image(samples)
		for image in images:
			image.save(save_dir / f"{saved}.png")
			saved += 1

