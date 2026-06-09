
_base_ = [
    '../_base_/datasets/base_cd.py',
    '../_base_/default_runtime.py']

import os
data_root = os.path.join(os.environ.get("CDPATH"), 'WHU_CD')

metainfo = dict(classes=('background', 'building'),
                palette=[[0, 0, 0], [255, 255, 255]])

crop_size = (256, 256)
data_preprocessor = dict(
    size=crop_size,
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53, 123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375, 58.395, 57.12, 57.375]
    )
seed = 42

objects_dict = {
    # buildings
    "single-family residential": 0, "dense residential": 0, "commercial area": 0, "church": 0, "building": 0,
    "industrial area": 0, "campus": 0,

    # others
    "intersection": 1, "bare land": 1, "shrubbery": 1, "fertile land": 1,
    "golf course": 1, "interchange": 1, "meadow": 1, "highway": 1, "freeway": 1, "road": 1,
    "parking lot": 1, "basketball court": 1, "ground track field": 1,
    "tree": 1, "prairie": 1, "runway": 1,
    "cars": 1, "impermeable surface": 1, "railway": 1, "park": 1, "square": 1,
    "container": 1, "chaparral": 1, "terrace": 1, "stadium": 1, "airport": 1
}

ref_classes = list(objects_dict.keys())

mc = [256, 512, 1024, 2050]
mc_dts = [258, 514, 1026, 2050]

ic = [512, 1024, 2048, 4100]
ic_dts = [516, 1028, 2052, 4100]

norm_cfg = dict(type='SyncBN', requires_grad=True)

find_unused_parameters = True
model = dict(
    type='LPMSNet',
    pretrained='pretrained/RN50.pt',
    context_length=64,
    text_head=False,
    objects_dict=objects_dict,
    freeze_te=False,
    use_dts=False,
    ref_classes=ref_classes,
    minus_channel=mc,
    # visualization_dir='./visualizations1',
    backbone=dict(
        type='CLIPResNetWithAttention',
        layers=[3, 4, 6, 3],
        output_dim=1024,
        input_resolution=512,
        style='pytorch'),
    text_encoder=dict(
        type='CLIPTextContextEncoder',
        context_length=77,
        embed_dim=1024,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12,
        style='pytorch'),
    context_decoder=dict(
        type='ContextDecoder',
        context_length=16,
        transformer_width=256,
        transformer_heads=4,
        transformer_layers=3,
        visual_dim=1024,
        dropout=0.1,
        outdim=1024,
        style='pytorch'),
    neck=dict(
        type='FPN',
        in_channels=ic,
        out_channels=256,
        num_outs=4),
    decode_head=dict(
        type='SwinTextDecode',
        in_channels=[256, 256, 256, 256],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        dropout_ratio=0.1,
        norm_cfg=norm_cfg,
        align_corners=False,
        num_classes=2,
        channels=256,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

# adamw optimizer, no weight decay for position embedding & layer norm
# in backbone
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=0.00002, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'relative_position_bias_table': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.)
        }))

param_scheduler = [
    dict(
        type='LinearLR', start_factor=1e-6, by_epoch=True, begin=0, end=5),
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=1.0,
        begin=5,
        end=100,
        by_epoch=True,
    )
]

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='train.txt'))
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='val.txt'))
test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='test.txt'))

# training schedule for 100e
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=120, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100, log_metric_by_epoch=True),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=True, interval=3, save_best='mIoU'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
