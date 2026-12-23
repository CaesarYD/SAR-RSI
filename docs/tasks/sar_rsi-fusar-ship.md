# FUSAR-Ship / ViT-B Task Contract

This document contains task-specific facts and compatibility constraints. For a
run, the frozen TaskSpec, BaselineSpec, and resolved protocol are authoritative.

## Data and evaluation

- Registry ID: `fusar-ship`; format: class folders under `TRAIN` and `TEST`.
  15 classes; 4200 TRAIN and 1043 TEST images, heavily imbalanced (Cargo 1692 /
  DiveVessel 2 / SAR 4 in TRAIN). The registry ID is a contract: the percent
  loader resolves class labels from `label_int_dict["fusar-ship"]` and opens
  `<data_path>/fusar-ship/...`, so the id must stay the folder-identical
  lowercase key; catalogue aliases are advisory only.
- Use a deterministic 30% per-class TRAIN subset with seed 2. The TRAIN complement is the research validation holdout, and TEST is final-only. Search, promotion, admission and diagnosis read the holdout.
- Imbalance consequence of the 30% subset: classes with fewer than ~4 TRAIN
  images contribute zero training samples (e.g. DiveVessel 2). This mirrors
  the v6 campaign and is protocol evidence, not a defect.
- Changing the percent, seed, split policy, or validation source creates a new
  protocol and artifact root. The optional TaskSpec
  `configs/task_specs/fusar_ship_example.yaml` records intent only.

## Model and baseline

The bundled manual BaselineSpec is
`configs/baselines/fusar_ship_vit_full_manual.yaml`: ViT-B/16
(`vit_base_patch16`) initialized from the `refined_checkpoint-80.pth` asset,
full-network fine-tuning, 100 epochs, batch size 100, AdamW absolute LR
`7.81e-05`, weight decay 5e-4, layer decay 0.75, warmup 2 epochs, drop path
0.1, label smoothing 0.05, no mixup/cutmix, FP32, and the RGB
Resize(256)-CenterCrop(224)-Normalize(0.5) transform (`standard_sar`). The
execution audit—not this page—determines the effective EXP-000 values.

## Strategy constraints

- Methods must declare `supported_model_families` covering the ViT-B/16 flat
  architecture and be consumed by the model registry; `full` and ViT-compatible
  PEFT methods are the reusable challenger space.
- Transform, precision, augmentation, and training-subset policy are explicit
  interventions. Never let them silently change EXP-000.
- FUSAR-Ship supports soft-distillation collaboration through the
  classification distillation adapter; the bundled TaskSpec uses
  `collaboration.mode: auto` with a one-round outer budget.

## Start

```powershell
python .\autoresearch.py init --task-spec .\configs\task_specs\fusar_ship_example.yaml
python .\autoresearch.py baseline --root .\auto_research\fusar_ship_workflow_v1
```

Use the TaskSpec workflow for all later phases (see
`docs/research/task-spec-workflow.md`). Direct `main_tune.py` commands are
implementation/debugging tools and do not advance a managed run.
