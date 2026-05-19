# Moirai-2 LoRA Fine-Tuning

LoRA fine-tuning recipe for `Salesforce/moirai-2.0-R-small` on per-symbol LOB
`mid_z` data, implemented to fill a gap in the released `uni2ts` library
(see [Why this exists](#why-this-exists)). Outputs land under
`results/tsfm/finetuned/moirai2_lora/`.

> **Part of:** the [LOB-TSFM Benchmark](../../README.md) (HSG Bachelor's
> thesis, 2026).
>
> **Result:** in the thesis evaluation, this is the **only fine-tuned TSFM
> configuration that gains accuracy** over its zero-shot baseline
> (+0.61 pp mean accuracy across 6 stocks × 5 horizons). See
> [`../../evaluation_master/main/`](../../evaluation_master/main/) for the
> per-cell CSVs.

## Why this exists

`uni2ts` does not ship a Moirai-2 fine-tuning recipe. Issue
[#231](https://github.com/SalesforceAIResearch/uni2ts/issues/231) (Sept 2025)
has been open with zero maintainer replies. However:

- `uni2ts.model.moirai2.Moirai2Module.forward(..., training_mode=True)`
  already returns `(preds, scaled_target)`. Salesforce left the training
  hook in.
- `uni2ts.loss.packed.PackedQuantileMAELoss` already implements the matching
  pinball loss.

The missing piece is the LightningModule wrapper, a single-patch causal data
pipeline, and the multi-token target alignment. This experiment supplies
those.

## Scope

- **LoRA only.** Full FT and other input signals are out of scope for this
  recipe.
- **Signal: `mid_z`** (rolling z-scored mid-price). Matches Chronos-2 LoRA
  for a head-to-head with the closest main-experiment FT model.
- **Per-symbol training**, single checkpoint reused across horizons.
- **`ctx=512`** (locked, matches all main thesis TSFM runs).

## Layout

```
experiments/moirai2_finetuning/
├── README.md          (this file)
├── configs/
│   └── lora_mid_z.yaml
├── data.py            mid_z parquet → 6-tensor causal windows
├── lit_module.py      Moirai2Finetune LightningModule + per-k quantile loss
├── lora_utils.py      PEFT wiring + trainable-param audit
├── inference.py       merge_and_unload → GluonTS predictor → parquet
├── train.py           CLI entry, per-symbol orchestration
├── tests/             shape / parity / alignment unit tests
└── notebooks/
    └── moirai2_lora_colab.ipynb
```

## Quickstart

Local sanity (no GPU required, runs in `.venv311`):

```bash
.venv311/bin/python -m experiments.moirai2_finetuning.tests.test_shapes
```

Full per-symbol run (Colab T4/A100):

```bash
python -m experiments.moirai2_finetuning.train \
  --processed-dir data/processed \
  --output-dir   results/tsfm/finetuned \
  --checkpoint-dir results/tsfm/ft_checkpoints \
  --symbols NVDA AMZN ARM DDOG SNPS TEAM \
  --context-len 512 \
  --num-steps 1000 --batch-size 16 --lr 1e-4 \
  --lora-r 8 --lora-alpha 16
```

Outputs:
- Adapters: `results/tsfm/ft_checkpoints/moirai2_{SYMBOL}/`
- Predictions: `results/tsfm/finetuned/moirai2_lora/mid/{SYMBOL}/predictions.parquet`

Then run `scripts/evaluate.py` as usual; it auto-discovers the new path.

## Implementation notes

- The Moirai-2 v2 paper underspecifies the exact multi-token target offset.
  This experiment uses alignment `token t predicts patches t+1..t+K` based on
  inspection of `Moirai2Forecast.forward`. Validated empirically by the
  alignment unit test (see `tests/`).
- `num_predict_token=4` is baked into the pretrained `out_proj` layer
  (`P × Q × K = 16 × 9 × 4 = 576`). Pinned and not exposed as a flag.
- `prediction_mask=0` during training. Supervision is causal-only via per-k
  shifted loss masks, not via Moirai's masked-region prediction path.
- LoRA targets only attention QKV/output and FFN gate/up/down projections;
  the input embedding and quantile output head stay frozen so the pretrained
  4×9×16 output structure is preserved.

## Status

Not upstreamed to `uni2ts` (issue
[#231](https://github.com/SalesforceAIResearch/uni2ts/issues/231) remains open
as of release). Issues and pull requests welcome.

## Out of scope

- Other input signals (`ofi`, `imb`, `spread`).
- Full (non-LoRA) fine-tuning.
