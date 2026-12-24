"""Run the saved fixed-template cross-dataset experiments."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    experiments = {p.stem: p for p in (ROOT / 'configs/experiments').glob('*.py')}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=sorted(experiments))
    parser.add_argument('--config', help='path to a dataset/template experiment config')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--data-dir', help='directory containing ACDC, BDD, mapillary and ROADWork_Data')
    parser.add_argument('--checkpoint-dir')
    parser.add_argument('--template-agg', choices=('adaptive',), help='select adaptive aggregation for a saved config')
    parser.add_argument('--indices', type=int, nargs='+', help='optional subset for smoke testing')
    parser.add_argument('--work-dir')
    args = parser.parse_args()
    if args.list:
        print('\n'.join(experiments)); return
    if not all([args.experiment or args.config, args.data_dir, args.checkpoint_dir]):
        parser.error('--config (or --experiment), --data-dir and --checkpoint-dir are required')
    checkpoint = Path(args.checkpoint_dir).resolve()
    for name in ['dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth', 'dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth', 'bpe_simple_vocab_16e6.txt.gz']:
        if not (checkpoint / name).is_file(): raise FileNotFoundError(checkpoint / name)
    os.environ['DINOV3_CKPT_DIR'] = str(checkpoint)
    from mmengine.config import Config
    from mmengine.runner import Runner
    import ovseg.datasets
    import ovseg.model
    import ovseg.metrics
    config_path = Path(args.config).resolve() if args.config else experiments[args.experiment]
    cfg = Config.fromfile(str(config_path))
    experiment_name = config_path.stem
    work = Path(args.work_dir).resolve() if args.work_dir else ROOT / 'worklog' / (experiment_name + '_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    if ROOT / 'worklog' not in work.parents: parser.error('--work-dir must be under this repository\'s worklog/')
    if (work / 'metrics.json').exists(): raise FileExistsError(work)
    cfg.work_dir = str(work)
    cfg.model.ckpt_path = str(checkpoint)
    cfg.model.name_path = str(ROOT / cfg.vocabulary)
    cfg.model.template_file = str(ROOT / cfg.model.template_file)
    if args.template_agg:
        cfg.model.template_agg = args.template_agg
    cfg.test_dataloader.dataset.data_root = str(Path(args.data_dir).resolve() / cfg.test_dataloader.dataset.data_root)
    cfg.test_evaluator.export_dir = str(work)
    if args.indices is not None: cfg.test_dataloader.dataset.indices = args.indices
    runner = Runner.from_cfg(cfg)
    metrics = {k:float(v) for k,v in runner.test().items()}
    count = len(runner.test_dataloader.dataset)
    exported = json.loads((work / 'dataset_metrics.json').read_text())
    assert exported['num_images'] == count
    result = dict(experiment=experiment_name,num_images=count,subset_indices=args.indices,metrics=metrics,complete=True)
    (work / 'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
