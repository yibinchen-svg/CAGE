# Training runs

Loss curves and epoch logs from the fine-tuning runs of the thesis
experiments, one directory per city:

```
boston/finetune/loss_plot.png, train_log.json
singapore/finetune/loss_plot.png, train_log.json
```

The model checkpoints of those runs were not kept. `scripts/train.py` writes
`best_model.pt`, `train_log.json` and `loss_plot.png` into the same
`<city>/<stage>/` directories, so a re-run lands next to these files.
