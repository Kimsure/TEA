vocabulary = 'configs/vocab/cls_cityscapes_19.txt'

test_dataloader = {'batch_size': 1,
 'dataset': {'data_prefix': {'img_path': 'validation/images',
                             'seg_map_path': 'validation/labels_TrainIds'},
             'data_root': 'mapillary',
             'pipeline': [{'type': 'LoadImageFromFile'},
                          {'keep_ratio': True,
                           'scale': (2048, 560),
                           'type': 'Resize'},
                          {'type': 'LoadAnnotations'},
                          {'type': 'PackSegInputs'}],
             'type': 'MapillaryCityscapes19Dataset'},
 'num_workers': 4,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}
