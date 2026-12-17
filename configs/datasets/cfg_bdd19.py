vocabulary = 'configs/vocab/cls_cityscapes_19.txt'

test_dataloader = {'batch_size': 1,
 'dataset': {'data_prefix': {'img_path': 'images/10k/val',
                             'seg_map_path': 'labels/val'},
             'data_root': 'BDD/bdd100k',
             'pipeline': [{'type': 'LoadImageFromFile'},
                          {'keep_ratio': True,
                           'scale': (2048, 560),
                           'type': 'Resize'},
                          {'type': 'LoadAnnotations'},
                          {'type': 'PackSegInputs'}],
             'type': 'BDD100KCityscapes19Dataset'},
 'num_workers': 4,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}
