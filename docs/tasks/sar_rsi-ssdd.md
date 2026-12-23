# SSDD / ViTDet Task Contract

This document contains task-specific facts and compatibility constraints. For a
run, the frozen TaskSpec, BaselineSpec, and resolved protocol are authoritative.

## Data and evaluation

- Registry ID: `SSDD`; COCO-format SAR ship detection.
- Dataset roots are resolved through `configs/datasets/catalog.yaml`.
- SSDD JSON category ID 0 is mapped to torchvision foreground label 1; model
  class 0 remains background.
- The bundled TaskSpec uses `annotations/train.json` for training and
  `annotations/test.json` for validation. That test file is not marked
  final-only in this protocol because detection v1 has no holdout adapter.
- Primary metric is native COCO-style `bbox_mAP` over IoU 0.50:0.95;
  mAP50/mAP75, AP80/AP85/AP90/AP95, and ignore semantics are also recorded.
- Training-subset sampling is deterministic by image ID and retains all boxes
  for every selected image. A subset or annotation-file change is a new protocol.

The optional `train_10.json` profile may run only when that annotation file is
present; preflight must block otherwise.

## Model and baseline

The detector is a window-attention ViT-B backbone with decomposed relative
position bias, SimpleFPN, and a torchvision Mask R-CNN/Faster R-CNN-style head.
The MAE checkpoint is loaded into the backbone and its SHA-256 identity is part
of the protocol/study evidence.

The manual baseline comes from
`configs/baselines/ssdd_vitdet_manual.yaml`. Exact model, checkpoint, epochs,
batch size, LR, decay, warmup, schedule, input size, augmentation, precision,
and evaluation cadence are owned by that file and verified by the EXP-000
execution audit. Do not copy numeric values from this document into a run.

## Strategy and collaboration constraints

- Detection manifests require five spaces: PEFT, augmentation, optimization,
  loss/regularization, and top-level `detection_head`; use
  `task: {plugin: object_detection}` to select this contract.
- Architecture selection is an outer, discrete search: create one challenger
  manifest per `detection_head.component_name`, then let Optuna tune only that
  architecture's declared parameters.  Do not put unrelated architecture
  families in one trial because their conditional parameters and losses make
  trial results incomparable.  The built-in comparable candidates are
  `vitdet_fasterrcnn` (two-stage Mask R-CNN), `vitdet_retinanet`,
  `vitdet_fcos` (one-stage), `vitdet_cascade_rcnn` (three-stage RoI cascade),
  and `vitdet_detr` (Hungarian set prediction).  They retain the same
  MAE-initialized ViTDet + SimpleFPN backbone.
- Use `docs/templates/detection-challenger-retinanet-manifest.json` and
  `docs/templates/detection-challenger-fcos-manifest.json` as the outer-search
  starting points.  They intentionally use `standard_detection`: the existing
  R-CNN-specific loss-weight plugins must not be applied to one-stage loss keys
  without a matching adapter.
- Cascade R-CNN and transformer/query detectors are not registered until they
  have an implementation that obeys the shared loss-dictionary and prediction
  contract.  The bundled Cascade and DETR implementations meet that contract;
  future variants still require the same verification rather than a name-only
  registration.
- Every detection-head parameter must be fixed or tunable in its own section.
  Fixed values and Optuna values are both passed to the model through
  `detection_head_params`, and are included in fingerprint and study identity.
- Detection registers `detection_fpn_feature_mse`. The frozen champion and
  challenger consume the same augmented image batch through their native
  detector preprocessing, and the adapter matches all shared 256-channel FPN
  levels after per-location channel normalization. It does not match proposals,
  queries, logits, boxes, or confidence-filtered detections.
- The bundled SSDD TaskSpec uses `collaboration.mode: always`, a fixed weight
  of 0.15, 12 training epochs, zero collaboration-search trials, and at most
  20 collaboration rounds. “Always” bypasses diversity/effect-size admission,
  but label/channel compatibility and the declared compute budget remain hard
  constraints. The champion is frozen; only the challenger is optimized.
- The bundled TaskSpec turns deterministic saturation into at most three
  auditable research-space expansions. Each approved expanded strategy must
  pre-register the fine-IoU panel, cite live optimizer parameter sources, and
  define two fully pinned Optuna arms differing in exactly one parameter. The
  controller enqueues both arms before TPE sampling; maximum rounds and GPU/
  failure budgets remain terminal.

## Verification and start

The protocol tests cover dataset/category mapping, transforms, native mAP,
checkpoint loading, one-batch forward/backward, FPN shapes, feature-KD gradient
isolation, and the registered adapter contract. A quick worker
smoke test is diagnostic only:

```powershell
python .\run_experiment.py --config .\configs\experiments\sar_rsi_ssdd.yaml --mode smoke
```

A managed run starts only through:

```powershell
python .\autoresearch.py init --task-spec .\configs\task_specs\ssdd_vitdet_example.yaml
python .\autoresearch.py baseline --root .\auto_research\ssdd_vitdet_workflow_v1
```

`gpus_per_trial` selects single-process or distributed launch. Rank 0 owns
Optuna, checkpoint, memory, and round bookkeeping; distributed evaluation
gathers predictions before metric computation.
