from __future__ import annotations

import math
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import tensor_to_pil_image


class Squeeze2x2(nn.Module):
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		B, C, H, W = x.shape
		assert H % 2 == 0 and W % 2 == 0
		x = x.view(B, C, H // 2, 2, W // 2, 2)
		x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
		return x.view(B, C * 4, H // 2, W // 2)

	def inverse(self, x: torch.Tensor) -> torch.Tensor:
		B, C, H, W = x.shape
		assert C % 4 == 0
		x = x.view(B, C // 4, 2, 2, H, W)
		x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
		return x.view(B, C // 4, H * 2, W * 2)


class ActNorm(nn.Module):
	def __init__(self, num_channels: int, eps: float = 1e-6):
		super().__init__()
		self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
		self.log_scale = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
		self.eps = eps
		self.initialized = False

	@torch.no_grad()
	def _initialize(self, x: torch.Tensor):
		mean = x.mean(dim=(0, 2, 3), keepdim=True)
		std = x.std(dim=(0, 2, 3), keepdim=True).clamp_min(self.eps)
		self.bias.data.copy_(-mean)
		self.log_scale.data.copy_(torch.log(1.0 / std))
		self.initialized = True

	def forward(self, x: torch.Tensor):
		if self.training and not self.initialized:
			self._initialize(x)
		y = (x + self.bias) * torch.exp(self.log_scale)
		ldj = torch.sum(self.log_scale) * x.shape[2] * x.shape[3]
		return y, ldj.expand(x.shape[0])

	def inverse(self, y: torch.Tensor):
		return y * torch.exp(-self.log_scale) - self.bias


class ChannelPermutation(nn.Module):
	def __init__(self, num_channels: int):
		super().__init__()
		perm = torch.randperm(num_channels)
		inv_perm = torch.argsort(perm)
		self.register_buffer("perm", perm)
		self.register_buffer("inv_perm", inv_perm)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return x[:, self.perm, :, :]

	def inverse(self, x: torch.Tensor) -> torch.Tensor:
		return x[:, self.inv_perm, :, :]


class AffineCoupling(nn.Module):
	def __init__(self, channels: int, hidden_channels: int = 128):
		super().__init__()
		self.channels = channels
		self.c_a = channels // 2
		self.c_b = channels - self.c_a
		self.net = nn.Sequential(
			nn.Conv2d(self.c_a, hidden_channels, 3, 1, 1),
			nn.SiLU(),
			nn.ReLU(inplace=True),
			nn.Conv2d(hidden_channels, hidden_channels, 1, 1, 0),
			nn.SiLU(),
			nn.Conv2d(hidden_channels, self.c_b * 2, 3, 1, 1),
		)
		# Start from near-identity to improve stability.
		nn.init.zeros_(self.net[-1].weight)
		nn.init.zeros_(self.net[-1].bias)

	def forward(self, x: torch.Tensor):
		xa, xb = torch.split(x, [self.c_a, self.c_b], dim=1)
		log_s, t = torch.chunk(self.net(xa), 2, dim=1)
		# Restrict scale to prevent pathological log-det explosion.
		log_s = 0.5 * torch.tanh(log_s)
		yb = xb * torch.exp(log_s) + t
		y = torch.cat([xa, yb], dim=1)
		log_det = log_s.flatten(start_dim=1).sum(dim=1)
		return y, log_det

	def inverse(self, y: torch.Tensor):
		ya, yb = torch.split(y, [self.c_a, self.c_b], dim=1)
		log_s, t = torch.chunk(self.net(ya), 2, dim=1)
		log_s = 0.5 * torch.tanh(log_s)
		xb = (yb - t) * torch.exp(-log_s)
		x = torch.cat([ya, xb], dim=1)
		return x


class FlowStep(nn.Module):
	def __init__(self, channels: int, hidden_channels: int = 128):
		super().__init__()
		self.actnorm = ActNorm(channels)
		self.permute = ChannelPermutation(channels)
		self.coupling = AffineCoupling(channels, hidden_channels)

	def forward(self, x: torch.Tensor):
		x, ld1 = self.actnorm(x)
		x = self.permute(x)
		x, log_det = self.coupling(x)
		return x, log_det + ld1

	def inverse(self, y: torch.Tensor):
		y = self.coupling.inverse(y)
		y = self.permute.inverse(y)
		y = self.actnorm.inverse(y)
		return y


class RealNVP(nn.Module):
	"""Glow-like flow for images in [-1, 1]."""

	def __init__(
		self,
		image_resolution: int = 64,
		channels: int = 3,
		hidden_channels: int = 128,
		num_steps: int = 8,
		num_levels: int = 2,
		alpha: float = 0.05,
	):
		super().__init__()
		self.image_resolution = image_resolution
		self.input_channels = channels
		if channels != 3:
			raise ValueError("This flow expects RGB images with 3 channels.")
		assert image_resolution % (2 ** num_levels) == 0
		self.num_levels = num_levels
		self.alpha = alpha

		self.levels = nn.ModuleList()
		cur_channels = channels
		for _ in range(num_levels):
			cur_channels *= 4
			level = nn.ModuleDict(
				{
					"squeeze": Squeeze2x2(),
					"steps": nn.ModuleList(
						[FlowStep(cur_channels, hidden_channels) for _ in range(num_steps)]
					),
				}
			)
			self.levels.append(level)
		self.latent_channels = cur_channels
		self.latent_resolution = image_resolution // (2 ** num_levels)

	def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
		dims = z[0].numel()
		return -0.5 * (z.flatten(start_dim=1).pow(2).sum(dim=1) + dims * math.log(2 * math.pi))

	def _preprocess(self, x: torch.Tensor):
		# x is in [-1, 1]
		x = (x + 1.0) * 0.5
		x = x.clamp(1e-6, 1 - 1e-6)
		x = x * (1 - 2 * self.alpha) + self.alpha
		y = torch.log(x) - torch.log1p(-x)
		ldj = torch.log(torch.tensor(1 - 2 * self.alpha, device=x.device)) - math.log(2.0)
		ldj = ldj + (-torch.log(x) - torch.log1p(-x))
		return y, ldj.flatten(start_dim=1).sum(dim=1)

	def _postprocess(self, y: torch.Tensor):
		x = torch.sigmoid(y)
		x = (x - self.alpha) / (1 - 2 * self.alpha)
		x = x * 2.0 - 1.0
		return x

	def encode(self, x: torch.Tensor):
		z, log_det = self._preprocess(x)
		for level in self.levels:
			z = level["squeeze"](z)
			for step in level["steps"]:
				z, ld = step(z)
				log_det = log_det + ld
		return z, log_det

	def decode(self, z: torch.Tensor):
		x = z
		for level in reversed(self.levels):
			for step in reversed(level["steps"]):
				x = step.inverse(x)
			x = level["squeeze"].inverse(x)
		x = self._postprocess(x)
		return x

	def log_prob(self, x: torch.Tensor):
		z, log_det = self.encode(x)
		return self._base_log_prob(z) + log_det

	def nll(self, x: torch.Tensor):
		return -self.log_prob(x).mean()

	@torch.no_grad()
	def sample(self, batch_size: int, device: torch.device | str):
		z = torch.randn(
			batch_size,
			self.latent_channels,
			self.latent_resolution,
			self.latent_resolution,
			device=device,
		)
		return self.decode(z)


def train_flow(
	model: RealNVP,
	dataloader,
	device: torch.device | str,
	num_steps: int = 100000,
	lr: float = 1e-4,
):
	"""Minimal training loop using maximum likelihood."""
	model.train().to(device)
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
		x = x + (torch.rand_like(x) - 0.5) * (2.0 / 255.0)
		x = x.clamp(-1.0, 1.0)
		loss = model.nll(x)

		optimizer.zero_grad()
		loss.backward()
		torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
		optimizer.step()

		losses.append(loss.item())

	return losses


@torch.no_grad()
def save_flow_samples(model: RealNVP, save_dir: str | Path, n_samples: int, batch_size: int = 64):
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

