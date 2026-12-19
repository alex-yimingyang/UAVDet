# ==============================================================================
# UAVDet V1 - fast multi-GPU training profile (used by launch_train.py)
# ==============================================================================
# Same model, optimizer, LR schedule, augmentation and effective batch size (64)
# as uavdet_a6000_2gpu_visdrone.py, so results stay comparable with the runs
# already reported. Only the throughput-related settings change:
#
#   * DataLoader workers: the parent config sets num_workers=0, which makes the
#     GPUs wait on CPU-side Mosaic/MixUp decoding every iteration. Workers are
#     turned back on here (launch_train.py sets the count from the CPU budget).
#   * cudnn.benchmark=True: inputs are always padded to 640x640, so cuDNN can
#     pick the fastest conv kernels once and reuse them.
#   * Logging every 50 iters instead of every iter (each log forces a GPU sync).
#   * Full validation (COCO mAP) after every epoch.
#   * The PeriodicBatchVisualizationHook only fires 8 times in the first 1000
#     iterations as a sanity check (it used to run every 50 iters).
#
# Batch size / gradient accumulation are passed in by launch_train.py so that
# batch_per_gpu x num_gpus x accumulative_counts stays at 64.
# ==============================================================================

_base_ = './uavdet_a6000_2gpu_visdrone.py'

default_scope = 'mmdet'

train_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    pin_memory=True,
    prefetch_factor=4)

val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True)

test_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True)

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

# EMA + the stage-2 pipeline switch are kept exactly as in the parent config.
custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PipelineSwitchHook',
        switch_epoch=180,
        switch_pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(
                keep_ratio=True,
                ratio_range=(0.1, 2.0),
                scale=(640, 640),
                type='RandomResize'),
            dict(crop_size=(640, 640), type='RandomCrop'),
            dict(type='YOLOXHSVRandomAug'),
            dict(prob=0.5, type='RandomFlip'),
            dict(
                pad_val=dict(img=(114, 114, 114)),
                size=(640, 640),
                type='Pad'),
            dict(type='PackDetInputs'),
        ]),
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
        input_size=640,
        priority=51),
]

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
        rule='greater',
        save_last=True),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))

log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=200,
    val_interval=1)

work_dir = './work_dirs/uavdet_fast_multigpu_visdrone'
