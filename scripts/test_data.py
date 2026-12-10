import cv2
import numpy as np
import os

# 随便找个文件测试
split = 'train'
fname = os.listdir('/root/autodl-tmp/datasets/WHU-OPT-SAR-MM/optical/train')[0]
opt = cv2.imread(f'/root/autodl-tmp/datasets/WHU-OPT-SAR-MM/optical/train/{fname}')
sar = cv2.imread(f'/root/autodl-tmp/datasets/WHU-OPT-SAR-MM/sar/train/{fname}', cv2.IMREAD_UNCHANGED)
lbl = cv2.imread(f'/root/autodl-tmp/datasets/WHU-OPT-SAR-MM/lbl/train/{fname}', cv2.IMREAD_UNCHANGED)

print(f"光学: {opt.shape}, SAR: {sar.shape}, 标签: {lbl.shape}")
print(f"标签中出现的像素值: {np.unique(lbl)}")