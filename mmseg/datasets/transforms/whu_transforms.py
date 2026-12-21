import mmcv
import mmengine.fileio as fileio
import numpy as np
from mmcv.transforms import BaseTransform
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class RemapLabel(BaseTransform):
    """将 WHU-OPT-SAR 的稀疏标签（10,20,...）映射为连续类别 ID（0~7）"""

    def __init__(self):
        self.mapping = {
            0: 0,    # background
            10: 1,   # farmland
            20: 2,   # city
            30: 3,   # village
            40: 4,   # water
            50: 5,   # forest
            60: 6,   # road
            70: 7    # others
        }

    def transform(self, results):
        seg = results['gt_seg_map']
        remapped = np.zeros_like(seg, dtype=np.uint8)
        for orig_val, new_val in self.mapping.items():
            remapped[seg == orig_val] = new_val
        results['gt_seg_map'] = remapped
        return results


@TRANSFORMS.register_module()
class SARTo3Channels(BaseTransform):
    """将单通道 SAR 图复制为 3 通道（后续双分支会用到）"""

    def transform(self, results):
        sar = results['sar']
        if sar.ndim == 2:
            sar = np.stack([sar] * 3, axis=-1)
        elif sar.ndim == 3 and sar.shape[-1] == 1:
            sar = np.repeat(sar, 3, axis=-1)
        elif sar.ndim == 3 and sar.shape[0] == 1:
            sar = np.repeat(sar.transpose(1, 2, 0), 3, axis=-1)
        results['sar'] = sar
        return results


@TRANSFORMS.register_module()
class LoadOpticalSARFromFile(BaseTransform):
    """同时加载成对的光学与 SAR 影像。

    Required Keys:
        - img_path: 光学影像路径
        - sar_path: SAR 影像路径

    Added Keys:
        - img: 光学影像 (H, W, 3) uint8 BGR
        - sar: SAR 影像 (H, W, C) uint8，C 通常为 1
        - img_shape / ori_shape
    """

    def __init__(self, imdecode_backend='pillow'):
        self.imdecode_backend = imdecode_backend

    def transform(self, results):
        optical_bytes = fileio.get(results['img_path'])
        sar_bytes = fileio.get(results['sar_path'])

        img = mmcv.imfrombytes(
            optical_bytes, flag='color', backend=self.imdecode_backend)
        sar = np.asarray(
            mmcv.imfrombytes(
                sar_bytes, flag='unchanged', backend=self.imdecode_backend))

        if sar.ndim == 2:
            sar = sar[..., None]
        elif sar.ndim == 3 and sar.shape[-1] not in (1, 3) \
                and sar.shape[0] in (1, 3):
            sar = sar.transpose(1, 2, 0)

        if img.shape[:2] != sar.shape[:2]:
            raise ValueError(
                'Optical and SAR image shapes do not match: '
                f'{img.shape[:2]} vs {sar.shape[:2]} '
                f'({results["img_path"]} / {results["sar_path"]})')

        results['img'] = img
        results['sar'] = sar
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'imdecode_backend={self.imdecode_backend!r})')


@TRANSFORMS.register_module()
class ConcatOpticalSAR(BaseTransform):
    """将光学与 SAR 按通道拼接成单张多通道图，使各空间增强同时作用于两种模态。

    拼接后通道顺序为 [optical (3ch), SAR (3ch)]，由
    DualModalSegDataPreProcessor 在前处理阶段重新拆回两个分支。
    """

    def __init__(self, optical_key='img', sar_key='sar'):
        self.optical_key = optical_key
        self.sar_key = sar_key

    def transform(self, results):
        optical = results[self.optical_key]
        sar = results[self.sar_key]
        assert optical.shape[:2] == sar.shape[:2], (
            f'Optical and SAR spatial shapes must match, got '
            f'{optical.shape[:2]} vs {sar.shape[:2]}')
        results[self.optical_key] = np.concatenate([optical, sar], axis=-1)
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'optical_key={self.optical_key!r}, '
                f'sar_key={self.sar_key!r})')