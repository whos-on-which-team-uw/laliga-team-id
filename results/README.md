# results/

Result tables of our run (written by `src/main.py`), and the demo output (`results/demo/`, written by `demo/demo.py`).

| File | Content |
|---|---|
| `club_results.csv` | the four club classifiers + majority baseline: validation, seen-match and unseen-match accuracy, macro F1 |
| `classifier_training_summary.csv` | epochs and best validation accuracy of each classifier |
| `optuna_trials.csv` | the 12 Optuna trials (6 pruned) and their hyperparameters |
| `yolo_test_results.csv` | YOLOv8n on the 13 test matches: precision, recall, mAP@0.5 and mAP@0.5:0.95 per class |
| `pipeline_results.csv` | full pipeline: club accuracy without YOLO (hand-drawn boxes), YOLO detection recall, with YOLO, and with the two known match clubs |
| `figures/` | charts: model comparison, per-club accuracy, confusion matrix, training curves of every model, Optuna search, YOLO training |
| `demo/` | annotated images and `predictions.csv` from the demo |
