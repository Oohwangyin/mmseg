# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor

from mmseg.registry import MODELS


@MODELS.register_module()
class ConcatFusion(BaseModule):
    """最朴素的双模态特征融合模块（baseline）。

    对每个选定尺度的特征，将光学与 SAR 特征按通道拼接后通过 1x1 卷积
    压回原通道数；未选中的尺度仅保留光学特征。作为后续注意力/门控等
    创新融合模块的对照基线。

    Args:
        in_channels (Sequence[int]): 各尺度特征通道数.
        fusion_indices (Sequence[int]): 需要做融合的特征层索引.
            Defaults to (0, 1, 2, 3).
        norm_cfg (dict, optional): 归一化层配置. Defaults to None.
        act_cfg (dict): 激活层配置. Defaults to dict(type='ReLU').
        init_cfg (dict or list[dict], optional): 初始化配置.
    """

    def __init__(self,
                 in_channels: Sequence[int],
                 fusion_indices: Sequence[int] = (0, 1, 2, 3),
                 norm_cfg: Optional[dict] = dict(
                     type='BN', requires_grad=True),
                 act_cfg: dict = dict(type='ReLU'),
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = list(in_channels)
        self.fusion_indices = list(fusion_indices)
        for idx in self.fusion_indices:
            assert 0 <= idx < len(self.in_channels), (
                f'fusion index {idx} out of range '
                f'(num_feature_levels={len(self.in_channels)})')

        self.fusion_convs = nn.ModuleList()
        for i in range(len(self.in_channels)):
            if i in self.fusion_indices:
                c = self.in_channels[i]
                self.fusion_convs.append(
                    ConvModule(
                        2 * c,
                        c,
                        kernel_size=1,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg))
            else:
                self.fusion_convs.append(nn.Identity())

    def forward(self, optical_feats: List[Tensor],
                sar_feats: List[Tensor]) -> List[Tensor]:
        assert len(optical_feats) == len(sar_feats) == len(self.in_channels), (
            f'Expected {len(self.in_channels)} feature levels, got '
            f'optical={len(optical_feats)}, sar={len(sar_feats)}')
        fused = []
        for i, (opt, sar, conv) in enumerate(
                zip(optical_feats, sar_feats, self.fusion_convs)):
            if i in self.fusion_indices:
                fused.append(conv(torch.cat([opt, sar], dim=1)))
            else:
                fused.append(opt)
        return fused

