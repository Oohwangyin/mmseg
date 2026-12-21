# configs/whu_baseline/pspnet_r50_fusion.py
# 光学-SAR 双分支基线：双 ResNet-50 编码器 + 逐尺度 Concat 融合 + PSPHead
# 训练超参与光学单分支 PSPNet 完全一致（24k iter, batch 8），保证可公平对比。
_base_ = ['../_base_/default_runtime.py']

# ================= 1. 数据配置 =================
dataset_type = 'OpticalSARDataset'
data_root = '/root/autodl-tmp/datasets/WHU-OPT-SAR/'
crop_size = (512, 512)
num_classes = 8
classes = ('background', 'farmland', 'city', 'village', 'water', 'forest',
           'road', 'others')

# ================= 2. 训练超参 =================
batch_size = 8
max_iters = 24000
val_interval = 4000

# ================= 3. 数据管线 =================
# 两个模态先拼成 6 通道（optical 3 + SAR 3）统一做空间增强，
# 进入模型前由 DualModalSegDataPreProcessor 拆回两个分支并各自归一化。
train_pipeline = [
    dict(type='LoadOpticalSARFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RemapLabel'),
    dict(type='SARTo3Channels'),
    dict(type='ConcatOpticalSAR'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomCrop', crop_size=crop_size),
    dict(type='PackSegInputs'),
]

val_pipeline = [
    dict(type='LoadOpticalSARFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RemapLabel'),
    dict(type='SARTo3Channels'),
    dict(type='ConcatOpticalSAR'),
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
        data_prefix=dict(
            optical_path='optical/train',
            sar_path='sar/train',
            seg_map_path='lbl/train'),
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
        data_prefix=dict(
            optical_path='optical/val',
            sar_path='sar/val',
            seg_map_path='lbl/val'),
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
        data_prefix=dict(
            optical_path='optical/test',
            sar_path='sar/test',
            seg_map_path='lbl/test'),
        img_suffix='.tif',
        seg_map_suffix='.tif',
        metainfo=dict(classes=classes),
        pipeline=val_pipeline))

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mFscore'])
test_evaluator = val_evaluator

# ================= 4. 模型配置 =================
resnet50_cfg = dict(
    type='ResNet',
    depth=50,
    num_stages=4,
    out_indices=(0, 1, 2, 3),
    dilations=(1, 1, 2, 4),
    strides=(1, 2, 1, 1),
    norm_cfg=dict(type='BN', requires_grad=True),
    norm_eval=False,
    style='pytorch',
    init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'))

model = dict(
    type='DualEncoderDecoder',
    data_preprocessor=dict(
        type='DualModalSegDataPreProcessor',
        # 光学：与单分支完全一致的 ImageNet RGB 均值 / 方差
        optical_mean=[123.675, 116.28, 103.53],
        optical_std=[58.395, 57.12, 57.375],
        # SAR：WHU-OPT-SAR 训练集统计（0~1 尺度 mean=0.2136, std=0.1897）
        sar_mean=[54.46, 54.46, 54.46],
        sar_std=[48.38, 48.38, 48.38],
        bgr_to_rgb=True,
        size=(512, 512),
        pad_val=0,
        seg_pad_val=255),
    backbone_optical=resnet50_cfg,
    backbone_sar=resnet50_cfg,
    # 基线融合：4 个尺度逐级 concat + 1x1 卷积压回原通道
    fusion=dict(
        type='ConcatFusion',
        in_channels=(256, 512, 1024, 2048),
        fusion_indices=(0, 1, 2, 3),
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU')),
    decode_head=dict(
        type='PSPHead',
        in_channels=2048,
        in_index=3,
        channels=512,
        pool_scales=(1, 2, 3, 6),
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

# ================= 5. 训练计划 =================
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
work_dir = './work_dirs/pspnet_r50_fusion'
