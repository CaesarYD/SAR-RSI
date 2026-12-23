# Task-Aware Challenger Strategy Spaces

Every AutoResearch challenger has four reusable training components:

1. `augmentation`: sample transform and optional batch mixing.
2. `peft`: parameter-update policy implemented as a `TuningMethod`.
3. `optimization`: optimizer construction and learning-rate schedule.
4. `loss_regularization`: supervised objective and differentiable regularizer.

Classification uses those four spaces. Object detection has a required fifth
first-class `detection_head` component. It owns the head family, every
head/neck/RPN/ROI parameter it consumes, and its Optuna ranges. A detection
manifest therefore contains `task: {plugin: object_detection}` plus a
top-level `detection_head` section with the same component contract as the
four reusable spaces. It is included in fingerprint and Optuna-study identity;
changing its family is a new causal hypothesis.

The fixed EXP-000 baseline is not a challenger. Completion targets are frozen
in the run's TaskSpec and evaluated by the controller, not by this component
contract.

## Identity and uniqueness

The manifest must name every component applicable to its task, fixed
parameters, hypotheses, rationale, expected strengths, and risks. Its
fingerprint must cover the complete normalized manifest and implementation
identifiers.

- Every round from 1 onward requires a non-empty fingerprint.
- The fingerprint must differ from every previously proposed/evaluated one.
- Renaming a strategy without changing its effective manifest is not a new
  strategy.
- Reusing some components is allowed when at least one evidence-backed design
  choice changes and the resulting composite fingerprint is genuinely new.
- A unique fingerprint is evidence, but it is not by itself a completion
  condition; use the frozen TaskSpec stopping policy.

## What counts as a new strategy

`research.strategy_family` is the controller-enforced identity of an
executable mechanism family. It uses a stable lowercase identifier such as
`optimizer_multistep`, `lsj_augmentation`, `detection_loss_reweighting`,
`lora_qkv`, or `vitdet_fasterrcnn_head`. It must never be the name of a
numeric knob such as `blr`, `warmup_epochs`, or `drop_path`.

One family and one structural mechanism key may create only one outer EXP.
The first study must jointly tune all compatible numeric dimensions. A repeated
family is not a new strategy even when its ranges, fixed values, or Optuna
sampler change; the controller rejects it from `run-round`. Continuation is
limited to the original study and requires diagnostic evidence of an incomplete
budget, a boundary optimum, or an untested interaction. It never creates a new
outer experiment. A continuation declaration carries non-empty
`continuation_evidence` references to the corresponding Diagnostic/Optuna
artifacts.

## Registered implementation pattern

```python
from strategies.components import (
    AugmentationStrategy,
    LossRegularizationStrategy,
    OptimizationStrategy,
    TuningMethod,
    register_augmentation,
    register_loss_regularization,
    register_optimization,
    register_tuning_method,
)

@register_tuning_method("agent_round_12_peft")
class AgentRound12PEFT(TuningMethod):
    @classmethod
    def get_search_space(cls):
        return {}

    def configure(self):
        return self.model

@register_augmentation("agent_round_12_aug")
class AgentRound12Augmentation(AugmentationStrategy):
    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def build_train_transform(cls, args, mean, std):
        raise NotImplementedError

@register_optimization("agent_round_12_optim")
class AgentRound12Optimization(OptimizationStrategy):
    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def build_optimizer(cls, param_groups, args, lr):
        raise NotImplementedError

    @classmethod
    def adjust_learning_rate(cls, optimizer, epoch, args):
        raise NotImplementedError

@register_loss_regularization("agent_round_12_objective")
class AgentRound12Objective(LossRegularizationStrategy):
    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def build_supervised_loss(cls, args, mixup_active=False):
        raise NotImplementedError
```

New modules must be explicitly listed by the manifest, reviewed with the
Strategy Plan, and archived under the owning `experiments/EXP-NNN/plugins/`
directory. The worker imports only that allowlist. Search-space key collisions,
missing registrations, incompatible components, unsupported parameters, or
silently ignored parameters reject the proposal before training.

Component implementations define behaviour and type safety. Experiment values
and fixed defaults belong in the selected profile; per-round fixed values and
Optuna ranges belong in the challenger manifest. Components must not introduce
silent fallback experiment values.

## Evidence-driven loop

1. Read champion and round evidence, including per-class gaps, disagreement,
   oracle gain, admission, collaboration, promotion, and failures.
2. State one causal hypothesis for the experiment and explain each component's
   role in isolating it.
3. Prefer existing components when evidence supports them; otherwise implement
   uniquely named, round-scoped components.
4. Test transform shape/range, trainable parameters, optimizer/LR behavior,
   hard/soft-target compatibility, and complete task-specific composition.
5. Run compilation and a one-batch forward/backward smoke test.
6. Submit only essential fixed parameters; let Optuna tune the remaining
   registered search space.
7. Archive manifest, fingerprint, implementation IDs, code, metrics, and
   analysis without mutating previous champion artifacts.

`standard_sar` is the deterministic standard preprocessing component. A
challenger that studies stochastic augmentation must register a different
component rather than silently changing the baseline transform.
