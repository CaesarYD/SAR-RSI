# Strategy Implementation Framework

Read this file before adding, changing, or debugging a training strategy. The
complete task-aware component contract is in
`docs/architecture/four-space-contract.md`.

## Current registries

The four reusable spaces live in `strategies/components.py`. Detection adds
its fifth `detection_head` space in `tasks/detection/heads.py`. Built-in tuning methods
registered there are:

- `full`
- `vpt`
- `hivit_last_n` (the current classification protocol's round-0 baseline method)

Do not document a method as built-in unless it is registered in source.
Historically evaluated plugins are evidence only and are not loaded into a new
TaskSpec run. A new implementation belongs to the current Strategy Plan and
manifest allowlist and is archived under its EXP directory.

Built-in non-PEFT components are:

- augmentation: `standard_sar`;
- optimization: `standard_optimizer_cosine`;
- loss/regularization: `standard_classification`.

## Where changes belong

- `strategies/components.py` or a generated plugin: trainable modules,
  freezing, prompts, LoRA, adapters, or other parameter-update mechanisms.
- `util/datasets_for_tune.py` or an augmentation plugin: preprocessing and
  sample transforms.
- `strategies/components.py` or a plugin: optimizer, schedule, batch mixing,
  objective, and regularization behavior.
- `main_tune.py`: common CLI and dispatch wiring.
- `models/registry.py`, `models/hivit.py`, `models/vit.py`, or
  `models/vision_transformer.py`: shared model construction and support that
  cannot be expressed through the strategy framework.

The SAR-RSI MSTAR transform is fixed to grayscale, CenterCrop(128), bicubic
Resize(input_size), raw `ToTensor` `[0,1]` intensity, and three-channel
repetition. The reference execution path is FP32. `--sar_normalize` and
`--amp` are explicit experimental switches and must be recorded in the study
identity when used.
Stochastic augmentation experiments must use a separately named component.
The legacy percentage protocol retains its old Resize/CenterCrop/Normalize
transform.

HiViT strategies must declare `supported_model_families = ("hivit",)` and use
`models.registry.describe_model_capabilities`. HiViT contains PatchMerge
modules, MLP-only stem blocks, attention blocks, multiple block dimensions,
and `fc_norm`; flat-ViT assumptions are rejected by the tuning registry.

## Required checks

Before a long run, verify:

1. Registry discovery resolves every manifest component (five for detection).
2. `research.strategy_family` is a new executable family, and the initial
   study contains all compatible numeric dimensions.
3. The manifest fingerprint is non-empty and not previously used.
4. Only intended parameters have `requires_grad=True`.
5. The optimizer contains exactly the intended trainable parameters.
6. Learning-rate derivation and schedule match the strategy.
7. Checkpoint loading restores all trainable tensors.
8. Transform output shape, dtype, and value range are valid.
9. Loss accepts the label format produced by batch mixing.
10. One batch completes forward, loss, backward, and optimizer step.

Keep implementation IDs and archived plugin source immutable after evaluation.
A refinement is a new strategy with a new fingerprint; it never rewrites old
round evidence.
