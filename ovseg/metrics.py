import csv
import json
from pathlib import Path
import numpy as np
from mmseg.evaluation.metrics import IoUMetric
from mmseg.registry import METRICS

@METRICS.register_module()
class ExportIoUDiceMetric(IoUMetric):
    """Keep MMSeg's metrics and export the dataset-level class counts too."""

    def __init__(self, export_dir, **kwargs):
        super().__init__(**kwargs)
        self.export_dir = Path(export_dir)

    def compute_metrics(self, results):
        metrics = super().compute_metrics(results)
        totals = [sum(values).double().cpu().numpy() for values in zip(*results)]
        intersect, union, pred, label = totals
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = intersect / union
            dice = 2 * intersect / (pred + label)
        rows = []
        for index, name in enumerate(self.dataset_meta['classes']):
            rows.append(dict(class_id=index, class_name=name, intersection=float(intersect[index]), union=float(union[index]), predicted_pixels=float(pred[index]), gt_pixels=float(label[index]), IoU_percent=float(iou[index] * 100) if np.isfinite(iou[index]) else None, Dice_percent=float(dice[index] * 100) if np.isfinite(dice[index]) else None))
        with (self.export_dir / 'per_class_metrics.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        payload = dict(num_images=len(results), metrics={key: float(value) for key, value in metrics.items()}, mIoU_unrounded_percent=float(np.nanmean(iou) * 100), mDice_unrounded_percent=float(np.nanmean(dice) * 100), classes=rows, definition='Sum class intersection/prediction/GT counts across the full dataset, then compute class IoU/Dice and macro-average; ignored GT pixels excluded; absent-class NaNs excluded as in MMSeg.')
        (self.export_dir / 'dataset_metrics.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
        return metrics
