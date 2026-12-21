# configs/whu_baseline/upernet_r50_sar.py
# UPerNet (ResNet-50) SAR 单分支基线（WHU-OPT-SAR 数据集，仅使用 sar 影像）
#
# 注意：数据、训练、验证、日志设置与 pspnet_r50_sar.py 完全一致，
# 以保证 24k 预算下的结果可以直接对比。
# 骨干仍然是同一个 ResNet-50 + torchvision 预训练权重，
# 仅按 UPerNet 的标准设计使用 stride /32（而非 PSPNet/DeepLab 的 dilated /8）。
_base_ = ['../_base_/default_runtime.py']

# ================= 1. 数据配置 =================
dataset_type = 'BaseSegDataset'
data_root = '/root/autodl-tmp/datasets/WHU-OPT-SAR/'
crop_size = (512, 512)
num_classes = 8
classes = ('background', 'farmland', 'city', 'village', 'water', 'forest',
           'road', 'others')

# ================= 2. 训练超参（与 PSPNet 一致） =================
# 4461 张训练图，batch 8 -> 约 558 iter/epoch
# 24000 iter 约等于 43 epoch；所有对比模型共用同一 schedule。
batch_size = 8
max_iters = 24000
val_interval = 4000

# ================= 3. 数据管线（与 PSPNet 一致） =================
# SAR 为单通道 uint8 tif，LoadImageFromFile 默认 color_type='color'
# 会将其复制为 3 通道（三通道数值相同），以复用 ImageNet 预训练骨干。
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    # 将 WHU-OPT-SAR 的稀疏标签（10,20,...70）映射为 0~7
    dict(type='RemapLabel'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomCrop', crop_size=crop_size),
    dict(type='PackSegInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RemapLabel'),
    dict(type='PackSegInputs'),
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='sar/train', seg_map_path='lbl/train'),
        img_suffix='.tif',
        seg_map_suffix='.tif',
        metainfo=dict(classes=classes),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='sar/val', seg_map_path='lbl/val'),
        img_suffix='.tif',
        seg_map_suffix='.tif',
        metainfo=dict(classes=classes),
        pipeline=val_pipeline))

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='sar/test', seg_map_path='lbl/test'),
        img_suffix='.tif',
        seg_map_suffix='.tif',
        metainfo=dict(classes=classes),
        pipeline=val_pipeline))

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mFscore'])
test_evaluator = val_evaluator

# ================= 4. 模型配置 =================
# UPerNet: ResNet-50 + FPN 多尺度融合（PPM + FPN），
# 使用 UPerNet 官方的标准 stride /32 骨干设置。
model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        # SAR 训练集统计（0~255 尺度 mean≈54.46, std≈48.38）
        mean=[54.46, 54.46, 54.46],
        std=[48.38, 48.38, 48.38],
        bgr_to_rgb=False,
        size=(512, 512),
        pad_val=0,
        seg_pad_val=255),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 1, 1),
        strides=(1, 2, 2, 2),
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        init_cfg=dict(
            type='Pretrained', checkpoint='torchvision://resnet50')),
    decode_head=dict(
        type='UPerHead',
        in_channels=[256, 512, 1024, 2048],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=512,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=1024,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# ================= 5. 训练计划（与 PSPNet 一致） =================
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005),
    clip_grad=None)

param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-4,
        power=0.9,
        begin=0,
        end=max_iters,
        by_epoch=False)
]

train_cfg = dict(
    type='IterBasedTrainLoop',
    max_iters=max_iters,
    val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=val_interval,
        save_best='mIoU',
        rule='greater',
        max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))

randomness = dict(seed=42, deterministic=False)
# 输出目录与其他模型分开，避免权重互相覆盖
work_dir = './work_dirs/upernet_r50_sar_24k'
