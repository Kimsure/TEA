vocabulary = 'configs/vocab/cls_roadwork_10.txt'

test_dataloader = {'batch_size': 1,
 'dataset': {'data_prefix': {'img_path': 'images',
                             'seg_map_path': 'gtFine_10/val'},
             'data_root': 'ROADWork_Data',
             'pipeline': [{'type': 'LoadImageFromFile'},
                          {'keep_ratio': True,
                           'scale': (2048, 560),
                           'type': 'Resize'},
                          {'type': 'LoadAnnotations'},
                          {'type': 'PackSegInputs'}],
             'type': 'Roadwork10Dataset'},
 'num_workers': 4,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}
