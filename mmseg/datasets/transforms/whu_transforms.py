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
        results['sar'] = sar
        return results