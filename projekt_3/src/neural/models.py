import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def append_coords(x: torch.Tensor) -> torch.Tensor:
    """Dokleja do mapy cech 2 kanały ze współrzędnymi (x, y) w zakresie [-1, 1] (CoordConv)."""
    b, _, h, w = x.shape
    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([x, coords], dim=1)


class UpFiLMBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_emb_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch + 2, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.film1 = nn.Linear(cond_emb_dim, out_ch * 2)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.film2 = nn.Linear(cond_emb_dim, out_ch * 2)

        self.act = nn.LeakyReLU(0.2, inplace=True)

    def _apply_film(self, h: torch.Tensor, cond_emb: torch.Tensor, film_layer: nn.Linear) -> torch.Tensor:
        gamma, beta = film_layer(cond_emb).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return h * (1.0 + gamma) + beta

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = append_coords(x)

        h = self.conv1(x)
        h = self._apply_film(self.norm1(h), cond_emb, self.film1)
        h = self.act(h)

        h = self.conv2(h)
        h = self._apply_film(self.norm2(h), cond_emb, self.film2)
        return self.act(h)


class ConditionalGenerator(nn.Module):
    def __init__(self, cond_dim: int, z_dim: int = 16, emb_dim: int = 256):
        super().__init__()
        self.cond_dim = cond_dim
        self.z_dim = z_dim

        # Enkoder parametrów sceny
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, emb_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(emb_dim, emb_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc_init = nn.Linear(emb_dim + z_dim, 256 * 4 * 4)

        # 4 -> 8 -> 16 -> 32 -> 64 -> 128
        self.up1 = UpFiLMBlock(256, 256, emb_dim)
        self.up2 = UpFiLMBlock(256, 128, emb_dim)
        self.up3 = UpFiLMBlock(128, 64, emb_dim)
        self.up4 = UpFiLMBlock(64, 32, emb_dim)
        self.up5 = UpFiLMBlock(32, 32, emb_dim)

        self.to_rgb = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, cond: torch.Tensor, z: torch.Tensor = None) -> torch.Tensor:
        if z is None:
            z = torch.zeros(cond.size(0), self.z_dim, device=cond.device, dtype=cond.dtype)

        cond_emb = self.cond_mlp(cond)
        h = self.fc_init(torch.cat([cond_emb, z], dim=1)).view(-1, 256, 4, 4)

        h = self.up1(h, cond_emb)  # 8x8
        h = self.up2(h, cond_emb)  # 16x16
        h = self.up3(h, cond_emb)  # 32x32
        h = self.up4(h, cond_emb)  # 64x64
        h = self.up5(h, cond_emb)  # 128x128
        return self.to_rgb(h)


class ConditionalDiscriminator(nn.Module):
    """Warunkowy Projection PatchGAN z CoordConv i Spectral Normalization."""

    def __init__(self, cond_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            # Wejście: RGB (3) + CoordConv (2) = 5 kanałów
            spectral_norm(nn.Conv2d(5, 64, kernel_size=4, stride=2, padding=1)),   # 64x64
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)), # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)),# 16x16
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1)),# 8x8
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out_conv = spectral_norm(nn.Conv2d(512, 1, kernel_size=3, padding=1))
        self.cond_proj = nn.Sequential(
            spectral_norm(nn.Linear(cond_dim, 256)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(256, 512)),
        )

    def forward(self, img: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = append_coords(img)
        feat = self.net(x)                                 # (B, 512, 8, 8)
        patch_logits = self.out_conv(feat)                 # (B, 1, 8, 8)
        cond_emb = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1)
        # proj = (feat * cond_emb).sum(dim=1, keepdim=True)  # (B, 1, 8, 8)
        proj = (feat * cond_emb).mean(dim=1, keepdim=True)
        return patch_logits + proj
