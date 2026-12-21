# configs/whu_baseline/ocrnet_r50_optical.py
# OCRNet (ResNet-50) 光学分支基线（WHU-OPT-SAR 数据集，仅使用 optical 影像）
_base_ = ['../_base_/default_runtime.py']

# ================= 1. 数据配置 =================
dataset_type = 'BaseSegDataset'
data_root = '/root/autodl-tmp/datasets/WHU-OPT-SAR/'
crop_size = (512, 512)
num_classes = 8
classes = ('background', 'farmland', 'city', 'village', 'water', 'forest',
           'road', 'others')

# ================= 2. 训练超参 =================
# 4461 张训练图，batch 8 -> 约 558 iter/epoch
# 24000 iter 约等于 43 epoch。
# 依据：80k 实验中 mIoU 在 16k 后进入平台期（best 47.60 @16k，80k 为 46.55），
# 因此统一缩短到 24k，节省训练成本；所有对比模型必须使用完全相同的 schedule。
batch_size = 8
max_iters = 24000
val_interval = 4000

# ================= 3. 数据管线 =================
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
        data_prefix=dict(img_path='optical/train', seg_map_path='lbl/train'),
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
        data_prefix=dict(img_path='optical/val', seg_map_path='lbl/val'),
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
        data_prefix=dict(img_path='optical/test', seg_map_path='lbl/test'),
        img_suffix='.tif',
        seg_map_suffix='.tif',
        metainfo=dict(classes=classes),
        pipeline=val_pipeline))

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mFscore'])
test_evaluator = val_evaluator

# ================= 4. 模型配置 =================
# OCRNet: ResNet-50 骨干 + FCN 辅助头 + OCRHead 主头（物体区域上下文）
# 骨干与 PSPNet / DeepLabV3+ 完全一致（同一 torchvision resnet50 预训练权重、
# dilations=(1,1,2,4)），仅解码头替换为 CascadeEncoderDecoder + OCRHead。
model = dict(
    type='CascadeEncoderDecoder',
    num_stages=2,
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        size=(512, 512),
        pad_val=0,
        seg_pad_val=255),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        init_cfg=dict(
            type='Pretrained', checkpoint='torchvision://resnet50')),
    decode_head=[
        dict(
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
        dict(
            type='OCRHead',
            in_channels=2048,
            in_index=3,
            channels=512,
            ocr_channels=256,
            dropout_ratio=0.1,
            num_classes=num_classes,
            norm_cfg=dict(type='BN', requires_grad=True),
            align_corners=False,
            loss_decode=dict(
                type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    ],
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# ================= 5. 训练计划 =================
# SGD + PolyLR，与官方 PSPNet R50 (8 张图总 batch) 配方一致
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
    # 每 4000 iter 验证一次，保存最后一次和 mIoU 最好的权重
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
work_dir = './work_dirs/ocrnet_r50_optical_24k'
