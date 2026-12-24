default_scope = 'mmseg'

launcher = 'none'

model = {'type': 'DinotxtSegmentation',
 'ckpt_path': '',
 'template_agg': 'adaptive',
 'alias_agg': 'logsumexp',
 'slide_crop': 336,
 'slide_stride': 112,
 'logit_scale': 40,
 'background': False,
 'pamr_steps': 0}

test_cfg = {'type': 'TestLoop'}

test_evaluator = {'type': 'ExportIoUDiceMetric', 'iou_metrics': ['mIoU', 'mDice']}

env_cfg = {'cudnn_benchmark': True,
 'mp_cfg': {'mp_start_method': 'fork', 'opencv_num_threads': 0},
 'dist_cfg': {'backend': 'nccl'}}

default_hooks = {'timer': {'type': 'IterTimerHook'},
 'logger': {'type': 'LoggerHook', 'interval': 50, 'log_metric_by_epoch': False}}

log_processor = {'by_epoch': False}

log_level = 'INFO'
