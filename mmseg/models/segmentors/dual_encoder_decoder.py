# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from mmseg.registry import MODELS
from mmseg.utils import (ConfigType, OptConfigType, OptMultiConfig,
                         OptSampleList, SampleList, add_prefix)
from .encoder_decoder import EncoderDecoder


@MODELS.register_module()
class DualEncoderDecoder(EncoderDecoder):
    """光学-SAR 双分支编码-解码分割器。

    与原生 ``EncoderDecoder`` 的区别：``extract_feat`` 接收两个模态的输入
    （dict{'optical': Tensor, 'sar': Tensor}），分别经过两条 backbone 提取
    多尺度特征，再由 ``fusion`` 模块融合后送入 decode_head。损失计算、
    辅助头与推理后处理逻辑直接复用 ``EncoderDecoder``。

    说明：数据经过 ``ConcatOpticalSAR`` 打包成多通道张量，由
    ``DualModalSegDataPreProcessor`` 拆分后以 dict 形式传给模型；为兼容
    直接传 tensor 的场景，这里也支持按通道拆分。

    Args:
        backbone_optical (ConfigType): 光学分支 backbone 配置.
        decode_head (ConfigType): 解码头配置.
        backbone_sar (OptConfigType): SAR 分支 backbone 配置. 为 None 时
            与光学分支共享同一个 backbone（Siamese，仅用于消融）.
        fusion (OptConfigType): 特征融合模块配置. 为 None 时仅使用光学特征.
        optical_channels (int): tensor 直接输入时光学所占通道数. Defaults to 3.
        neck (OptConfigType): 融合后的 neck 配置. Defaults to None.
        auxiliary_head (OptConfigType): 辅助解码头配置. Defaults to None.
        train_cfg (OptConfigType): 训练配置. Defaults to None.
        test_cfg (OptConfigType): 测试配置. Defaults to None.
        data_preprocessor (OptConfigType): 数据前处理配置. Defaults to None.
        pretrained (str, optional): 光学 backbone 预训练权重.
        init_cfg (dict or list[dict], optional): 初始化配置.
    """

    def __init__(self,
                 backbone_optical: ConfigType,
                 decode_head: ConfigType,
                 backbone_sar: OptConfigType = None,
                 fusion: OptConfigType = None,
                 optical_channels: int = 3,
                 neck: OptConfigType = None,
                 auxiliary_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 pretrained: Optional[str] = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(
            backbone=backbone_optical,
            decode_head=decode_head,
            neck=neck,
            auxiliary_head=auxiliary_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            pretrained=pretrained,
            init_cfg=init_cfg)
        self.backbone_sar = MODELS.build(backbone_sar) \
            if backbone_sar is not None else None
        self.fusion = MODELS.build(fusion) if fusion is not None else None
        self.optical_channels = optical_channels

    def _split_inputs(self, inputs):
        if isinstance(inputs, dict):
            return inputs['optical'], inputs['sar']
        optical = inputs[:, :self.optical_channels]
        sar = inputs[:, self.optical_channels:]
        return optical, sar

    def extract_feat(self, inputs: Union[Tensor, dict]) -> List[Tensor]:
        """分别提取光学与 SAR 特征并融合。"""
        optical, sar = self._split_inputs(inputs)
        optical_feats = self.backbone(optical)
        sar_backbone = self.backbone_sar \
            if self.backbone_sar is not None else self.backbone
        sar_feats = sar_backbone(sar)

        if self.fusion is not None:
            x = self.fusion(optical_feats, sar_feats)
        else:
            x = optical_feats

        if self.with_neck:
            x = self.neck(x)
        return x

    def predict(self,
                inputs: Union[Tensor, dict],
                data_samples: OptSampleList = None) -> SampleList:
        if data_samples is not None:
            batch_img_metas = [
                data_sample.metainfo for data_sample in data_samples
            ]
        else:
            first = inputs['optical'] if isinstance(inputs, dict) else inputs
            shape = first.shape[2:]
            batch_img_metas = [
                dict(
                    ori_shape=shape,
                    img_shape=shape,
                    pad_shape=shape,
                    padding_size=[0, 0, 0, 0])
            ] * first.shape[0]

        seg_logits = self.inference(inputs, batch_img_metas)
        return self.postprocess_result(seg_logits, data_samples)

    def slide_inference(self, inputs: Union[Tensor, dict],
                        batch_img_metas: List[dict]) -> Tensor:
        """支持 dict 输入的滑窗推理。"""
        if not isinstance(inputs, dict):
            return super().slide_inference(inputs, batch_img_metas)

        h_stride, w_stride = self.test_cfg.stride
        h_crop, w_crop = self.test_cfg.crop_size
        first = inputs['optical']
        batch_size, _, h_img, w_img = first.size()
        out_channels = self.out_channels
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = first.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = first.new_zeros((batch_size, 1, h_img, w_img))
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_inputs = {
                    k: v[:, :, y1:y2, x1:x2]
                    for k, v in inputs.items()
                }
                batch_img_metas[0]['img_shape'] = crop_inputs['optical'].shape[2:]
                crop_seg_logit = self.encode_decode(crop_inputs,
                                                    batch_img_metas)
                preds += F.pad(
                    crop_seg_logit,
                    (int(x1), int(preds.shape[3] - x2), int(y1),
                     int(preds.shape[2] - y2)))
                count_mat[:, :, y1:y2, x1:x2] += 1
        assert (count_mat == 0).sum() == 0
        seg_logits = preds / count_mat
        return seg_logits
