"""Small vocal-separation networks trained from scratch (2.3.2).

Every model follows UVR's MDX-Net contract: input and output are spectrograms
[batch, 4, DIM_F, n_frames] (L-real, L-imag, R-real, R-imag), the output being
the spectrogram of the vocals. n_frames is DIM_T in UVR, fewer during training
(random crops); the U-Nets need it divisible by 2 ** levels.

Architectures:
    conv_mask    a stack of 3x3 convolutions predicting a mask (baseline network)
    unet_mask    a small U-Net predicting a mask: same idea, much larger
                 receptive field (with 3 levels: 96 bins and frames, i.e.
                 ~1 kHz and ~2.2 s around a bin, against 9 for conv_mask)
    unet_direct  the same U-Net predicting the vocals' spectrogram directly

Mask models: the network sees log-magnitudes and outputs a mask in [0, 1] per
channel and time-frequency bin; the vocals are mask * mixture (real and
imaginary parts multiplied by the same mask, so the mixture's phase is kept).
A mask can only remove energy, which makes it an easy, stable output: at
initialisation (mask ~0.5) the output is already half the mixture.
"""

import torch
from torch import nn

from src.spectrograms import DIM_F

ARCHITECTURES = ("conv_mask", "unet_mask", "unet_direct")
EPS = 1e-8


def log_magnitudes(spectrogram: torch.Tensor):
    """[B, 4, F, T] -> [B, 3, F, T]: log(1 + |L|), log(1 + |R|), and the bin's
    frequency (0 to 1). Convolutions are translation invariant: without this
    channel the network could not tell 100 Hz from 5 kHz in a local patch."""
    left = torch.sqrt(spectrogram[:, 0] ** 2 + spectrogram[:, 1] ** 2 + EPS)
    right = torch.sqrt(spectrogram[:, 2] ** 2 + spectrogram[:, 3] ** 2 + EPS)
    magnitudes = torch.log1p(torch.stack([left, right], dim=1))
    n_bins = spectrogram.shape[2]
    frequency = torch.linspace(0, 1, n_bins, device=spectrogram.device).view(1, 1, n_bins, 1)
    frequency = frequency.expand(spectrogram.shape[0], 1, n_bins, spectrogram.shape[3])
    return torch.cat([magnitudes, frequency], dim=1)


def apply_mask(spectrogram: torch.Tensor, mask: torch.Tensor):
    """spectrogram [B, 4, F, T], mask [B, 2, F, T] (one per stereo channel)."""
    return torch.cat([spectrogram[:, 0:2] * mask[:, 0:1], spectrogram[:, 2:4] * mask[:, 1:2]], dim=1)


class ConvMask(nn.Module):
    """depth 3x3 convolutions of `width` channels, then a 1x1 convolution to
    the 2 masks. Receptive field: (2 * depth + 1) bins and frames."""

    def __init__(self, width: int = 16, depth: int = 4):
        super().__init__()
        layers, channels = [], 3
        for _ in range(depth):
            layers += [nn.Conv2d(channels, width, 3, padding=1), nn.ReLU()]
            channels = width
        layers.append(nn.Conv2d(channels, 2, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, spectrogram):
        return apply_mask(spectrogram, torch.sigmoid(self.net(log_magnitudes(spectrogram))))


def conv_block(in_channels: int, out_channels: int):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """levels times: conv block, then halve frequency and time (stride-2
    convolution); a bottleneck; then the way back up with transposed
    convolutions and skip connections. Channels: width, 2 width, 4 width..."""

    def __init__(self, in_channels: int, out_channels: int, width: int = 16, levels: int = 3):
        super().__init__()
        channels = [width * 2**i for i in range(levels + 1)]
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        previous = in_channels
        for level in range(levels):
            self.encoders.append(conv_block(previous, channels[level]))
            self.downs.append(nn.Conv2d(channels[level], channels[level + 1], 2, stride=2))
            previous = channels[level + 1]
        self.bottleneck = conv_block(channels[levels], channels[levels])
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in reversed(range(levels)):
            self.ups.append(nn.ConvTranspose2d(channels[level + 1], channels[level], 2, stride=2))
            self.decoders.append(conv_block(2 * channels[level], channels[level]))
        self.head = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], dim=1))
        return self.head(x)


class UNetMask(nn.Module):
    def __init__(self, width: int = 16, levels: int = 3):
        super().__init__()
        self.unet = UNet(3, 2, width, levels)

    def forward(self, spectrogram):
        return apply_mask(spectrogram, torch.sigmoid(self.unet(log_magnitudes(spectrogram))))


class UNetDirect(nn.Module):
    """Same U-Net, fed with the raw spectrogram (and the frequency channel),
    returning the 4 channels of the vocals' spectrogram with no constraint.
    The raw values span several orders of magnitude (loud bass, quiet highs),
    which is what the mask models avoid."""

    def __init__(self, width: int = 16, levels: int = 3):
        super().__init__()
        self.unet = UNet(5, 4, width, levels)

    def forward(self, spectrogram):
        frequency = log_magnitudes(spectrogram)[:, 2:3]
        return self.unet(torch.cat([spectrogram, frequency], dim=1))


def build_model(architecture: str, width: int = 16, depth: int = 4, levels: int = 3):
    if architecture == "conv_mask":
        return ConvMask(width, depth)
    if architecture == "unet_mask":
        return UNetMask(width, levels)
    if architecture == "unet_direct":
        return UNetDirect(width, levels)
    raise ValueError(f"unknown architecture {architecture!r}, expected one of {ARCHITECTURES}")


def count_parameters(model: nn.Module):
    return sum(p.numel() for p in model.parameters())


# DIM_F must be divisible by 2 ** levels for the U-Nets (2048 = 2 ** 11)
assert DIM_F % 2**5 == 0
