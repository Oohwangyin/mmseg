# configs/whu_baseline/pspnet_r50_optical.py
_base_ = [
    '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_160k.py' # 直接继承官方的训练计划
]

# ================= 1. 数据配置 =================
dataset_type = 'BaseSegDataset'
data_root = '/root/autodl-tmp/datasets/WHU-OPT-SAR/'  # 你的绝对路径
crop_size = (512, 512)
num_classes = 8
classes = ('background', 'farmland', 'city', 'village', 'water', 'forest', 'road', 'others')

# 图像归一化参数（用 ImageNet 的标准即可）
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# 自定义标签映射 Transform（直接把刚才我给你的 RemapLabel 逻辑写成类，直接放在配置里即可）
# 为了不改源码，我们在这里直接定义这个 Transform 的注册代码比较麻烦，但 MMSeg 支持传列表或直接调用库
# 最简单的方法是：因为暂时不想创建自定义文件，我们可以在命令行临时用，或者直接在这里声明一个简单的映射。
# 但为了跑通，最最简洁的方法是把标签 10,20 等映射直接在 dataset 层做（但 MMSeg 不支持）。
# 所以我们需要一个极简的 transform。请先在 mmseg/datasets/transforms/loading.py 里贴入 RemapLabel，或者在配置里这样写：

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    # 如果你已经在 mmseg/datasets/transforms/whu_transforms.py 写了 RemapLabel，这里直接写 type='RemapLabel'
    # 如果还没写，暂时不要用，先跑一下原图看看是否报错（但类别映射不对会导致训练无法收敛）。
    # 强烈建议你花1分钟把之前说的 RemapLabel 和 SARTo3Channels 放进 __init__.py 注册。
    dict(type='RemapLabel'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomCrop', crop_size=crop_size),
    dict(type='PackSegInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RemapLabel'),
    dict(type='PackSegInputs')
]

train_dataloader = dict(
    batch_size=4, num_workers=4, persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='optical/train', seg_map_path='lbl/train'),
        img_suffix='.tif',            # <--- 新增
        seg_map_suffix='.tif',        # <--- 新增
        metainfo=dict(classes=classes),
        pipeline=train_pipeline))

# 修改 val_dataloader
val_dataloader = dict(
    batch_size=1, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='optical/val', seg_map_path='lbl/val'),
        img_suffix='.tif',            # <--- 新增
        seg_map_suffix='.tif',        # <--- 新增
        metainfo=dict(classes=classes),
        pipeline=val_pipeline))

test_dataloader = val_dataloader


# ================= 新增：评估器配置 =================
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mFscore'])
test_evaluator = val_evaluator

# ================= 2. 模型配置 =================
# 直接使用官方自带的 PSPNet，改一下类别数
model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        size=(512, 512),
        pad_val=0,
        seg_pad_val=255
    ),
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
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    decode_head=dict(
        type='PSPHead',
        in_channels=2048,
        in_index=3,
        channels=512,
        pool_scales=(1, 2, 3, 6),
        dropout_ratio=0.1,
        num_classes=num_classes, # 这里变成 8
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=1024,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=num_classes, # 这里变成 8
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    # 训练和测试配置
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))