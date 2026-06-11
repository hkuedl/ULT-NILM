from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ult_nilm.utils.base import BaseModule


class FrequencyFeatureExtractor(BaseModule):
    def __init__(
        self,
        input_size: int,
        output_size: int = 64,
        apply_smoothing: bool = True,
        apply_conv: bool = True,
    ):
        super().__init__()
        if input_size is None or input_size <= 0:
            raise ValueError("input_size must be a positive integer")
        self.input_size = input_size
        self.output_size = output_size
        self.apply_smoothing = apply_smoothing
                                                                            
                                                                        
        self.apply_conv = apply_conv

                                                                            
        self.projection = nn.Conv1d(2, output_size, kernel_size=3, padding=1)

    @property
    def module_str(self) -> str:
        return f"FrequencyFeatureExtractor({self.input_size}->{self.output_size})"

    @property
    def config(self) -> dict:
        return {
            "name": FrequencyFeatureExtractor.__name__,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "apply_smoothing": self.apply_smoothing,
            "apply_conv": self.apply_conv,
        }

    @staticmethod
    def build_from_config(config: dict) -> "FrequencyFeatureExtractor":
        return FrequencyFeatureExtractor(**config)

    def _smooth(self, x: torch.Tensor) -> torch.Tensor:
        seq_length = x.shape[-1]
        window = torch.hann_window(seq_length, device=x.device)
        if x.dim() == 3:
            window = window.view(1, 1, -1).expand_as(x)
        elif x.dim() == 4:
            window = window.view(1, 1, 1, -1).expand_as(x)
        else:
            raise ValueError(f"unsupported input rank: {x.dim()}")
        return x * window

    def forward(self, x: torch.Tensor, out_length: int | None = None) -> torch.Tensor:
        batch_size = x.shape[0]
        x_flat = x.reshape(batch_size, 1, -1)

        if self.apply_smoothing:
            x_flat = self._smooth(x_flat)

        x_rfft = torch.fft.rfft(x_flat, dim=-1)
        real = x_rfft.real
        imag = x_rfft.imag

                                                                             
        amplitude = torch.sqrt(real**2 + imag**2) / self.input_size
        phase = torch.atan2(imag, real)

                                                               
        spectral = torch.cat([amplitude, phase], dim=1)

                                                                        
        features = self.projection(spectral)

                                                                               
        if out_length is not None and features.shape[-1] != out_length:
            features = F.interpolate(features, size=out_length, mode="linear", align_corners=False)
        return features
