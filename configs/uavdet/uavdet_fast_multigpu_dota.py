# ==============================================================================
# UAVDet V1 - fast multi-GPU training on DOTA v1.0 (horizontal boxes)
# ==============================================================================
# Data is prepared by launch_train.py --dataset dota1.0:
#   * DOTA v1.0 train/val images are cut into 1024x1024 tiles with 200 px
#     overlap (the standard single-scale DOTA protocol),
#   * oriented polygons are turned into horizontal boxes (min/max of the 4
#     corners); an object is kept in a tile if >= 70 % of its box is inside,
#   * "difficult" objects are stored as iscrowd=1, so they are ignored in
#     training and in the COCO evaluation (as in the official DOTA HBB task).
#
# Validation numbers are COCO-style mAP on the val tiles. They are not the
# official DOTA server metric (that needs merged full-image predictions on the
# unlabeled test set).
#
# Model / optimizer / augmentation follow uavdet_fast_multigpu_visdrone.py,
# with 15 classes, 1024 px inputs and a 100-epoch schedule (DOTA tiles are
# ~2.4x more images than VisDrone train, at 2.6x the pixels each).
# ==============================================================================

_base_ = './uavdet_fast_multigpu_visdrone.py'

default_scope = 'mmdet'

dataset_type = 'CocoDataset'
data_root = 'data/dota1.0/'
img_size = 1024
max_epochs = 100
switch_epoch = 90

metainfo = dict(
    classes=('plane', 'ship', 'storage-tank', 'baseball-diamond',
             'tennis-court', 'basketball-court', 'ground-track-field',
             'harbor', 'bridge', 'large-vehicle', 'small-vehicle',
             'helicopter', 'roundabout', 'soccer-ball-field', 'swimming-pool'),
    palette=[(165, 42, 42), (189, 183, 107), (0, 255, 0), (255, 0, 0),
             (138, 43, 226), (255, 128, 0), (255, 0, 255), (0, 255, 255),
             (255, 193, 193), (0, 51, 153), (255, 250, 205), (0, 139, 139),
             (255, 255, 0), (147, 116, 116), (0, 0, 255)])

model = dict(
    bbox_head=dict(num_classes=15),
    test_cfg=dict(max_per_img=1000))

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='CachedMosaic', img_scale=(img_size, img_size), pad_val=114.0),
    dict(
        type='RandomResize',
        scale=(img_size * 2, img_size * 2),
        ratio_range=(0.1, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=(img_size, img_size)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5, direction=['horizontal', 'vertical']),
    dict(type='Pad', size=(img_size, img_size), pad_val=dict(img=(114, 114, 114))),
    dict(
        type='CachedMixUp',
        img_scale=(img_size, img_size),
        ratio_range=(1.0, 1.0),
        max_cached_images=20,
        pad_val=(114, 114, 114)),
    dict(type='PackDetInputs'),
]

train_pipeline_stage2 = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=(img_size, img_size),
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=(img_size, img_size)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5, direction=['horizontal', 'vertical']),
    dict(type='Pad', size=(img_size, img_size), pad_val=dict(img=(114, 114, 114))),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(img_size, img_size), keep_ratio=True),
    dict(type='Pad', size=(img_size, img_size), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor')),
]

train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        _delete_=True,
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=2),
        pipeline=train_pipeline,
        backend_args=None))

val_dataloader = dict(
    batch_size=4,
    dataset=dict(
        _delete_=True,
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='val/'),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=None))

test_dataloader = val_dataloader

val_evaluator = dict(
    _delete_=True,
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val.json',
    metric='bbox',
    proposal_nums=(1000, 100, 10),
    classwise=True,
    format_only=False)
test_evaluator = val_evaluator

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PipelineSwitchHook',
        switch_epoch=switch_epoch,
        switch_pipeline=train_pipeline_stage2),
    # Sanity-check images: predictions on the same few val images at iters
    # 10, 25, 50, 100, 200, 400, 700, 1000, then never again (interval=0).
    # Saved to <work_dir>/sanity_vis/ and pushed to the phone by launch_train.py.
    dict(
        type='PeriodicBatchVisualizationHook',
        interval=0,
        warmup_iters=(10, 25, 50, 100, 200, 400, 700, 1000),
        num_samples=4,
        score_thr=0.3,
        iou_thr=0.5,
        out_dir='sanity_vis',
        input_size=img_size,
        priority=51),
]

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-05, by_epoch=False, begin=0, end=1000),
    dict(
        type='CosineAnnealingLR',
        eta_min=0.0001,
        begin=max_epochs // 2,
        end=max_epochs,
        T_max=max_epochs // 2,
        by_epoch=True,
        convert_to_iter_based=True),
]

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1)

work_dir = './work_dirs/uavdet_fast_multigpu_dota'
