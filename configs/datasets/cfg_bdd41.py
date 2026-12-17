vocabulary = 'configs/vocab/cls_inpaint41.txt'

test_dataloader = {'batch_size': 1,
 'dataset': {'data_prefix': {'img_path': 'bdd_inpaint41/images',
                             'seg_map_path': 'bdd_inpaint41/labels'},
             'data_root': 'BDD',
             'pipeline': [{'type': 'LoadImageFromFile'},
                          {'keep_ratio': True,
                           'scale': (2048, 560),
                           'type': 'Resize'},
                          {'type': 'LoadAnnotations'},
                          {'type': 'PackSegInputs'}],
             'type': 'BDD100KInpaint41Dataset'},
 'num_workers': 4,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}
