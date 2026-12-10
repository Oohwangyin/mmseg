import os
import cv2
import numpy as np
import shutil
import random

# ================= 配置区域 =================
RAW_DATA_DIR = "/root/autodl-tmp/datasets/WHU-OPT-SAR"          # 原始平铺数据路径
OUTPUT_DIR = "/root/autodl-tmp/datasets/WHU-OPT-SAR-MM"       # 整理后的输出路径
SPLIT_FILE = os.path.join(RAW_DATA_DIR, "The division of the dataset.txt")
VAL_RATIO = 0.2                       # 从训练集划分20%作为验证集
CROP_SIZE = 512                       # 裁剪尺寸
STRIDE = 512                          # 裁剪步长（无重叠）
# ============================================

def parse_split_file(filepath):
    """解析官方提供的划分txt"""
    with open(filepath, 'r') as f:
        content = f.read()
    
    train_str = content.split("train:")[1].split("test:")[0]
    test_str = content.split("test:")[1]
    
    train_list = [line.strip() for line in train_str.splitlines() if line.strip()]
    test_list = [line.strip() for line in test_str.splitlines() if line.strip()]
    return train_list, test_list

def crop_and_save(img_opt, img_sar, img_lbl, base_name, split, out_dir):
    """同步裁剪三张图像并保存"""
    h, w = img_lbl.shape[:2]
    patch_idx = 0
    
    for y in range(0, h - CROP_SIZE + 1, STRIDE):
        for x in range(0, w - CROP_SIZE + 1, STRIDE):
            # 裁剪
            patch_opt = img_opt[y:y+CROP_SIZE, x:x+CROP_SIZE]
            patch_sar = img_sar[y:y+CROP_SIZE, x:x+CROP_SIZE]
            patch_lbl = img_lbl[y:y+CROP_SIZE, x:x+CROP_SIZE]
            
            # 过滤掉全黑的无效标签图（可选，视数据集情况而定）
            if np.max(patch_lbl) == 0:
                continue
                
            # 新的文件名，例如 NH49E004021_0_0.tif
            new_name = f"{base_name}_{y}_{x}.tif"
            
            cv2.imwrite(os.path.join(out_dir, "optical", split, new_name), patch_opt)
            cv2.imwrite(os.path.join(out_dir, "sar", split, new_name), patch_sar)
            cv2.imwrite(os.path.join(out_dir, "lbl", split, new_name), patch_lbl)
            patch_idx += 1

def main():
    # 1. 读取划分
    train_list, test_list = parse_split_file(SPLIT_FILE)
    random.seed(42)
    random.shuffle(train_list)
    val_size = int(len(train_list) * VAL_RATIO)
    val_list = train_list[:val_size]
    train_list = train_list[val_size:]
    
    splits = {'train': train_list, 'val': val_list, 'test': test_list}
    modalities = ['optical', 'sar', 'lbl']

    # 2. 创建所有输出文件夹
    for split_name in splits.keys():
        for mod in modalities:
            os.makedirs(os.path.join(OUTPUT_DIR, mod, split_name), exist_ok=True)

    # 3. 遍历并裁剪
    for split_name, file_list in splits.items():
        print(f"正在处理 {split_name} 集，共 {len(file_list)} 张大图...")
        for filename in file_list:
            base_name = os.path.splitext(filename)[0]
            
            # 读取原始大图
            img_opt = cv2.imread(os.path.join(RAW_DATA_DIR, "optical", filename))
            img_sar = cv2.imread(os.path.join(RAW_DATA_DIR, "sar", filename), cv2.IMREAD_UNCHANGED) # 读灰度
            img_lbl = cv2.imread(os.path.join(RAW_DATA_DIR, "lbl", filename), cv2.IMREAD_UNCHANGED)
            
            if img_opt is None or img_sar is None or img_lbl is None:
                print(f"[警告] 读取失败: {filename}")
                continue
                
            crop_and_save(img_opt, img_sar, img_lbl, base_name, split_name, OUTPUT_DIR)

    print("数据裁剪及整理完成！请查看 data/whu_opt_sar 目录。")

if __name__ == "__main__":
    main()