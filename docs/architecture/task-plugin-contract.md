# Task Plugin Contract

The AutoResearch controller is task-independent. A task plugin owns model
construction, data semantics, supervised loss, evaluation, and smoke tests;
the controller consumes a named primary metric and artifacts.

`tasks.registry.TaskPlugin` defines the boundary. Its evaluation result is a
`MetricReport(primary_name, primary_value, direction, metrics)`. Classification
uses `top1_accuracy`; object detection uses `bbox_mAP`.

## Detection heads

Detection heads are registered through `tasks.detection.heads.DetectionHead`.
For object detection they are the required fifth first-class strategy space,
alongside PEFT, augmentation, optimization, and loss/regularization. Changing
a head family is a structural AutoResearch hypothesis. Every consumed head
parameter must be either fixed or tuned in the manifest; both paths are merged
into `detection_head_params` before model construction. Head identity,
parameters, search schema, and implementation version are included in the
challenger fingerprint and study identity.

The `object_detection` plugin is runnable end-to-end for the bundled SSDD
protocol (`configs/experiments/sar_rsi_ssdd.yaml`, protocol doc
`docs/tasks/sar_rsi-ssdd.md`): it owns the COCO dataset adapter
(`tasks/detection/data.py`), the ViTDet-style model
(`models/vitdet.py` + `vitdet_fasterrcnn` head), the detection trainer
(`tasks/detection/trainer.py`), native COCO mAP evaluation
(`tasks/detection/evaluate.py`), a one-batch smoke test, and a task-owned
`run` dispatcher. The champion-challenger loop is shared: the orchestrator
skips collaboration only for tasks without a distillation adapter and compares
those single models directly on the primary metric. Detection registers a
task-owned FPN feature adapter and uses its own same-image loader and trainer;
it does not reuse classification logits, diversity metrics, or proposal
matching. The SSDD TaskSpec selects unconditional (`always`) collaboration with
a fixed preregistered weight and zero hyperparameter-search trials.

## Executable task and transfer contracts

`tasks.registry` now exports `TrainingRequest`, `TrainingResult`, and the
shared `MetricReport` from `engine.metrics`. A new task implements `train`,
`restore`, `evaluate`, `preflight`, `output_signature`, `strategy_schema`, and
`distillation_adapters`. `engine.task_runtime.run_task_round` runs its baseline,
independent study, optional transfer study, checkpoint selection and evidence
recording. No task-name branch is needed in that executor. The existing image
classification and detection runners remain compatible; their fixed trainers
also have `TrainingRequest` wrappers. Classification pair evaluation has moved
to `tasks/classification/collaboration.py`, and its existing full-batch KL loss
delegates to `ClassificationDistillationAdapter` without changing the formula.

Each candidate from the generic runner stores `metric` with `primary_name`,
`primary_value`, `direction`, `scale`, `unit`, and `evaluation_protocol_id`.
Search, best-epoch selection and promotion honor direction. Comparisons reject
different named metric protocols. `metric_value` reads historical `accuracy`
records without rewriting them; compatibility runners retain that alias.

## Distillation adapters

The adapters in `tasks/distillation.py` expose:

- `check_pair`: a `CompatibilityReport` with explicit reasons and alignment;
- `build_batch`: teacher/student inputs, targets, valid mask and alignment;
- `compute_loss` / `loss_from_outputs`: a `LossReport` with valid-unit count
  and normalization, with teacher outputs detached;
- `measure_transfer_evidence`: task-specific evidence or explicit unavailability;
- `identity`: version, implementation hashes, normalization and projection policy.

Implemented losses are classification soft KL on `[N,C]`, regression output
MSE on `[N,D]`, segmentation pixel KL on `[N,C,H,W]`, and detection
feature-pyramid MSE over shared `[N,C,H,W]` levels. The detection adapter
bilinearly aligns spatial sizes, requires equal batch/channel semantics, and
normalizes channel vectors before averaging their per-location squared L2
distance across spatial positions and levels. The segmentation
adapter requires an explicit shared spatial grid and boolean `[N,H,W]` mask.
It does not guess geometric correspondence, resize unmatched crops, or treat
ignored pixels as valid. A caller must first map different views to a shared
grid. Empty valid sets return a differentiable zero. No trainable projection
module is currently introduced, so checkpoints contain no hidden projection
state. Detection prediction matching and token/vocabulary mapping are
deliberately not part of the feature adapter.

The training owner freezes the teacher and uses evaluation mode. Full-batch
transfer means all **valid aligned units**, independent of prediction accuracy
or confidence. Compatibility and budgets remain mandatory in `always` mode.
The generic runner defaults to an error for an incompatible required adapter;
`collaboration.on_incompatible: skip` explicitly permits a recorded skip.
`auto` does not turn missing evidence into zero or approval. Existing
classification admission semantics are preserved by its compatibility runner.

## Task-owned strategy spaces

Existing classification/detection manifests keep their version-1 four/five-space
validators. New tasks declare `manifest_version: 2` and a `spaces` mapping from
space to component to consumed parameter specifications. Version-2 manifests
use `components`, with fixed/tunable parameter mappings; every consumed
parameter has exactly one owner. Unexpected spaces, unknown components and
unused/multiply-owned parameters fail before training. Component identity,
implementation, fixed values and search schema are included in fingerprints.
See `docs/templates/task-challenger-manifest.json` for a runnable regression
proposal. This format does not require all tasks to have a PEFT or head space.

New TaskSpec protocols contain `task_contract`: plugin schema, implementation
hashes, adapter identities and shared runtime hashes. Grounding and Strategy
requests carry this capability snapshot. The control plane and worker reject
implementation drift. Transfer studies also bind both checkpoint digests,
adapter/alignment identity, settings, seed, metric and protocol. Keep old run
roots immutable; use a new root after changing these implementations.

## CPU reference and validation

`configs/task_specs/regression_cpu_example.yaml` is a small synthetic example
using explicit train/validation JSON arrays and a scratch linear baseline.
Run it through the normal `autoresearch.py init`, `ground`, `baseline`,
`diagnose`, `prepare-strategy`, `run-round` sequence. Grounding/diagnostic
reports still require agent analysis; the example does not fabricate them.
The reference task supports linear and tanh-MLP models, Adam, RMSE minimization,
one device per trial, and regression-MSE transfer with zero/positive weights.
For this generic runner, `search_trials: 0` means one fixed continuation using
`collaboration.weight`; positive search budgets must be at least two so both
zero and positive controls fit without silently increasing the budget.
It is an interface reference, not a benchmark of regression performance.

Use `python -m unittest discover -s tests -p test_task_adapters.py` for the
CPU acceptance tests. They launch a real managed baseline and challenger,
run both searches, finalize diagnosis, restore the chosen checkpoint and
compare its score. Other tests cover legacy metric reading, protocol mismatch,
classification KL equivalence, teacher gradients, incompatible units, missing
evidence, pixel masking and segmentation backward/checkpoint round trips.
The pixel adapter is tested with a small convolutional model; a complete
segmentation dataset/model task plugin is a separate integration.
