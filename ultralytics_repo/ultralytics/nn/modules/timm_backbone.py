# ====================================================================
# WRAPPER BACKBONE TIMM PRETRAINED (CONVNEXT V2, DLL.) UNTUK ULTRALYTICS
# Dipisahkan dari custom_modules.py agar eksperimen sebelumnya tetap utuh.
# ====================================================================

import torch
import torch.nn as nn

__all__ = ["TimmBackbone"]


class TimmBackbone(nn.Module):
    """Wrapper backbone timm (pretrained default) yang mengeluarkan multi-scale feature maps."""

    def __init__(
        self,
        model_name: str = "convnextv2_pico",
        pretrained: bool = True,
        out_indices: tuple[int, ...] | list[int] = (1, 2, 3),
        normalize_input: bool = True,
    ):
        """Inisialisasi model timm dengan features_only=True untuk diambil oleh layer Index."""
        super().__init__()
        import timm

        self.model_name = model_name
        self.out_indices = tuple(out_indices)
        self.normalize_input = normalize_input
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=self.out_indices,
        )

        # Ultralytics mengirim tensor gambar RGB dalam rentang [0, 1]; sesuaikan ke mean/std timm.
        data_cfg = timm.data.resolve_model_data_config(self.backbone)
        mean = data_cfg.get("mean", (0.485, 0.456, 0.406))
        std = data_cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass menghasilkan list feature map sesuai out_indices (mis. [P3, P4, P5])."""
        if self.normalize_input:
            x = (x - self.mean.to(dtype=x.dtype)) / self.std.to(dtype=x.dtype)
        return self.backbone(x)
