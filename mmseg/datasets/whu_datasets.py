# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp

import mmengine
import mmengine.fileio as fileio

from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class OpticalSARDataset(BaseSegDataset):
    """WHU-OPT-SAR 双模态数据集，每条样本同时给出光学与 SAR 影像路径。

    目录结构::

        data_root/
        ├── optical/{train,val,test}/*.tif
        ├── sar/{train,val,test}/*.tif
        └── lbl/{train,val,test}/*.tif

    与 BaseSegDataset 的区别仅在于 data_list 中额外包含 ``sar_path``，
    供 LoadOpticalSARFromFile 读取。
    """

    def __init__(self,
                 data_prefix=dict(
                     optical_path='', sar_path='', seg_map_path=''),
                 img_suffix='.tif',
                 seg_map_suffix='.tif',
                 **kwargs):
        super().__init__(
            data_prefix=data_prefix,
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            **kwargs)

    def load_data_list(self):
        data_list = []
        optical_dir = self.data_prefix.get('optical_path', None)
        sar_dir = self.data_prefix.get('sar_path', None)
        ann_dir = self.data_prefix.get('seg_map_path', None)

        if not osp.isdir(self.ann_file) and self.ann_file:
            assert osp.isfile(self.ann_file), \
                f'Failed to load `ann_file` {self.ann_file}'
            lines = mmengine.list_from_file(
                self.ann_file, backend_args=self.backend_args)
            for line in lines:
                img_name = line.strip()
                data_info = dict(
                    img_path=osp.join(
                        optical_dir, img_name + self.img_suffix),
                    sar_path=osp.join(sar_dir, img_name + self.img_suffix))
                if ann_dir is not None:
                    data_info['seg_map_path'] = osp.join(
                        ann_dir, img_name + self.seg_map_suffix)
                data_info['label_map'] = self.label_map
                data_info['reduce_zero_label'] = self.reduce_zero_label
                data_info['seg_fields'] = []
                data_list.append(data_info)
        else:
            suffix_len = len(self.img_suffix)
            for img in fileio.list_dir_or_file(
                    dir_path=optical_dir,
                    list_dir=False,
                    suffix=self.img_suffix,
                    recursive=True,
                    backend_args=self.backend_args):
                data_info = dict(
                    img_path=osp.join(optical_dir, img),
                    sar_path=osp.join(sar_dir, img))
                if ann_dir is not None:
                    seg_map = img[:-suffix_len] + self.seg_map_suffix
                    data_info['seg_map_path'] = osp.join(ann_dir, seg_map)
                data_info['label_map'] = self.label_map
                data_info['reduce_zero_label'] = self.reduce_zero_label
                data_info['seg_fields'] = []
                data_list.append(data_info)
            data_list = sorted(data_list, key=lambda x: x['img_path'])
        return data_list
