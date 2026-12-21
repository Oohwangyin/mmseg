# Copyright (c) OpenMMLab. All rights reserved.
from numbers import Number
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from mmengine.model import BaseDataPreprocessor

from mmseg.registry import MODELS
from mmseg.utils import stack_batch


@MODELS.register_module()
class SegDataPreProcessor(BaseDataPreprocessor):
    """Image pre-processor for segmentation tasks.

    Comparing with the :class:`mmengine.ImgDataPreprocessor`,

    1. It won't do normalization if ``mean`` is not specified.
    2. It does normalization and color space conversion after stacking batch.
    3. It supports batch augmentations like mixup and cutmix.


    It provides the data pre-processing as follows

    - Collate and move data to the target device.
    - Pad inputs to the input size with defined ``pad_val``, and pad seg map
        with defined ``seg_pad_val``.
    - Stack inputs to batch_inputs.
    - Convert inputs from bgr to rgb if the shape of input is (3, H, W).
    - Normalize image with defined std and mean.
    - Do batch augmentations like Mixup and Cutmix during training.

    Args:
        mean (Sequence[Number], optional): The pixel mean of R, G, B channels.
            Defaults to None.
        std (Sequence[Number], optional): The pixel standard deviation of
            R, G, B channels. Defaults to None.
        size (tuple, optional): Fixed padding size.
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value. Default: 0.
        seg_pad_val (float, optional): Padding value of segmentation map.
            Default: 255.
        padding_mode (str): Type of padding. Default: constant.
            - constant: pads with a constant value, this value is specified
              with pad_val.
        bgr_to_rgb (bool): whether to convert image from BGR to RGB.
            Defaults to False.
        rgb_to_bgr (bool): whether to convert image from RGB to RGB.
            Defaults to False.
        batch_augments (list[dict], optional): Batch-level augmentations
        test_cfg (dict, optional): The padding size config in testing, if not
            specify, will use `size` and `size_divisor` params as default.
            Defaults to None, only supports keys `size` or `size_divisor`.
    """

    def __init__(
        self,
        mean: Sequence[Number] = None,
        std: Sequence[Number] = None,
        size: Optional[tuple] = None,
        size_divisor: Optional[int] = None,
        pad_val: Number = 0,
        seg_pad_val: Number = 255,
        bgr_to_rgb: bool = False,
        rgb_to_bgr: bool = False,
        batch_augments: Optional[List[dict]] = None,
        test_cfg: dict = None,
    ):
        super().__init__()
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        self.seg_pad_val = seg_pad_val

        assert not (bgr_to_rgb and rgb_to_bgr), (
            '`bgr2rgb` and `rgb2bgr` cannot be set to True at the same time')
        self.channel_conversion = rgb_to_bgr or bgr_to_rgb

        if mean is not None:
            assert std is not None, 'To enable the normalization in ' \
                                    'preprocessing, please specify both ' \
                                    '`mean` and `std`.'
            # Enable the normalization in preprocessing.
            self._enable_normalize = True
            self.register_buffer('mean',
                                 torch.tensor(mean).view(-1, 1, 1), False)
            self.register_buffer('std',
                                 torch.tensor(std).view(-1, 1, 1), False)
        else:
            self._enable_normalize = False

        # TODO: support batch augmentations.
        self.batch_augments = batch_augments

        # Support different padding methods in testing
        self.test_cfg = test_cfg

    def forward(self, data: dict, training: bool = False) -> Dict[str, Any]:
        """Perform normalization、padding and bgr2rgb conversion based on
        ``BaseDataPreprocessor``.

        Args:
            data (dict): data sampled from dataloader.
            training (bool): Whether to enable training time augmentation.

        Returns:
            Dict: Data in the same format as the model input.
        """
        data = self.cast_data(data)  # type: ignore
        inputs = data['inputs']
        data_samples = data.get('data_samples', None)
        # TODO: whether normalize should be after stack_batch
        if self.channel_conversion and inputs[0].size(0) == 3:
            inputs = [_input[[2, 1, 0], ...] for _input in inputs]

        inputs = [_input.float() for _input in inputs]
        if self._enable_normalize:
            inputs = [(_input - self.mean) / self.std for _input in inputs]

        if training:
            assert data_samples is not None, ('During training, ',
                                              '`data_samples` must be define.')
            inputs, data_samples = stack_batch(
                inputs=inputs,
                data_samples=data_samples,
                size=self.size,
                size_divisor=self.size_divisor,
                pad_val=self.pad_val,
                seg_pad_val=self.seg_pad_val)

            if self.batch_augments is not None:
                inputs, data_samples = self.batch_augments(
                    inputs, data_samples)
        else:
            assert len(inputs) == 1, (
                'Batch inference is not support currently, '
                'as the image size might be different in a batch')
            # pad images when testing
            if self.test_cfg:
                inputs, padded_samples = stack_batch(
                    inputs=inputs,
                    size=self.test_cfg.get('size', None),
                    size_divisor=self.test_cfg.get('size_divisor', None),
                    pad_val=self.pad_val,
                    seg_pad_val=self.seg_pad_val)
                for data_sample, pad_info in zip(data_samples, padded_samples):
                    data_sample.set_metainfo({**pad_info})
            else:
                inputs = torch.stack(inputs, dim=0)

        return dict(inputs=inputs, data_samples=data_samples)


@MODELS.register_module()
class DualModalSegDataPreProcessor(SegDataPreProcessor):
    """面向双分支（光学 + SAR）输入的数据前处理器。

    数据管线通过 ConcatOpticalSAR 把光学与 SAR 拼成一张多通道图进入
    dataloader；本前处理器负责：

    1. 按通道拆回 optical 与 sar 两个模态；
    2. 各自使用独立的 mean/std 归一化（光学做 BGR->RGB 转换）；
    3. 对两种模态做一致的 padding 并整理成 dict 输入给模型。

    Args:
        optical_mean (Sequence[Number]): 光学影像通道均值.
        optical_std (Sequence[Number]): 光学影像通道标准差.
        sar_mean (Sequence[Number]): SAR 影像通道均值.
        sar_std (Sequence[Number]): SAR 影像通道标准差.
        optical_channels (int): 拼接输入中光学所占通道数. Defaults to 3.
        sar_channels (int): 拼接输入中 SAR 所占通道数. Defaults to 3.
        bgr_to_rgb (bool): 是否将光学通道从 BGR 转为 RGB. Defaults to False.
        size (tuple, optional): 固定 padding 尺寸.
        size_divisor (int, optional): padding 到该整数的倍数.
        pad_val (float): 影像 padding 值. Defaults to 0.
        seg_pad_val (float): 标签 padding 值. Defaults to 255.
        test_cfg (dict, optional): 测试阶段的 padding 配置.
    """

    def __init__(self,
                 optical_mean: Sequence[Number],
                 optical_std: Sequence[Number],
                 sar_mean: Sequence[Number],
                 sar_std: Sequence[Number],
                 optical_channels: int = 3,
                 sar_channels: int = 3,
                 bgr_to_rgb: bool = False,
                 size: Optional[tuple] = None,
                 size_divisor: Optional[int] = None,
                 pad_val: Number = 0,
                 seg_pad_val: Number = 255,
                 test_cfg: dict = None):
        # 基类仅复用 padding / stack 逻辑，不启用单模态归一化
        super().__init__(
            mean=None,
            std=None,
            size=size,
            size_divisor=size_divisor,
            pad_val=pad_val,
            seg_pad_val=seg_pad_val,
            bgr_to_rgb=False,
            test_cfg=test_cfg)
        self.optical_channels = optical_channels
        self.sar_channels = sar_channels
        self.bgr_to_rgb = bgr_to_rgb

        assert len(optical_mean) == optical_channels
        assert len(optical_std) == optical_channels
        assert len(sar_mean) == sar_channels
        assert len(sar_std) == sar_channels

        self.register_buffer(
            'optical_mean',
            torch.tensor(optical_mean, dtype=torch.float32).view(-1, 1, 1),
            False)
        self.register_buffer(
            'optical_std',
            torch.tensor(optical_std, dtype=torch.float32).view(-1, 1, 1),
            False)
        self.register_buffer(
            'sar_mean',
            torch.tensor(sar_mean, dtype=torch.float32).view(-1, 1, 1),
            False)
        self.register_buffer(
            'sar_std',
            torch.tensor(sar_std, dtype=torch.float32).view(-1, 1, 1),
            False)

    def _pad_and_stack(self, tensors: List[torch.Tensor],
                       target_hw) -> torch.Tensor:
        h, w = target_hw
        padded = []
        for t in tensors:
            pad_h = max(h - t.shape[-2], 0)
            pad_w = max(w - t.shape[-1], 0)
            padded.append(F.pad(t, (0, pad_w, 0, pad_h), value=0))
        return torch.stack(padded, dim=0)

    def forward(self, data: Dict, training: bool = False) -> Dict[str, Any]:
        data = self.cast_data(data)
        inputs = data['inputs']
        data_samples = data.get('data_samples', None)

        total_ch = self.optical_channels + self.sar_channels
        for inp in inputs:
            if inp.shape[0] != total_ch:
                raise ValueError(
                    f'Expected {total_ch} concatenated channels '
                    f'(optical {self.optical_channels} + '
                    f'sar {self.sar_channels}), but got {inp.shape[0]}')

        optical = [
            inp[:self.optical_channels].float() for inp in inputs
        ]
        sar = [
            inp[self.optical_channels:total_ch].float() for inp in inputs
        ]

        if self.bgr_to_rgb and self.optical_channels == 3:
            optical = [x[[2, 1, 0]] for x in optical]

        optical = [(x - self.optical_mean) / self.optical_std for x in optical]
        sar = [(x - self.sar_mean) / self.sar_std for x in sar]

        if training:
            assert data_samples is not None, (
                'During training, `data_samples` must be defined.')
            optical_batch, data_samples = stack_batch(
                inputs=optical,
                data_samples=data_samples,
                size=self.size,
                size_divisor=self.size_divisor,
                pad_val=self.pad_val,
                seg_pad_val=self.seg_pad_val)
        else:
            assert len(optical) == 1, (
                'Batch inference is not supported currently, '
                'as the image size might be different in a batch')
            if self.test_cfg:
                optical_batch, padded_samples = stack_batch(
                    inputs=optical,
                    data_samples=data_samples,
                    size=self.test_cfg.get('size', None),
                    size_divisor=self.test_cfg.get('size_divisor', None),
                    pad_val=self.pad_val,
                    seg_pad_val=self.seg_pad_val)
                if data_samples is not None:
                    for data_sample, pad_info in zip(data_samples,
                                                     padded_samples):
                        data_sample.set_metainfo({**pad_info})
            else:
                optical_batch = torch.stack(optical, dim=0)

        sar_batch = self._pad_and_stack(sar,
                                        optical_batch.shape[-2:])

        return dict(
            inputs=dict(optical=optical_batch, sar=sar_batch),
            data_samples=data_samples)
