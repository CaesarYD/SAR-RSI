# TaskSpec Configuration

New AutoResearch runs have three configuration layers with distinct ownership.

## 1. TaskSpec: user intent

`configs/task_specs/*.yaml` records objective, registered dataset, train and
validation policy, metric name/direction/scale, stopping criteria,
collaboration policy, GPU/time budget, worker profile, BaselineSpec path, and a
fresh artifact root. Values observed after training must never be used to edit
a frozen TaskSpec.

Required stopping values are minimum and maximum completed challenger rounds,
target directed gain over EXP-000, meaningful gain, plateau patience, and
failure limit. Required collaboration values are mode (`always`, `never`, or
`auto`), search trials, training epochs, and maximum outer collaboration rounds.

`research_space` is optional and defaults to terminal saturation. Set
`saturation_action: expand` with a positive `max_expansion_cycles` to replace
manual reopen loops with a bounded Expansion Agent phase. The block can also
require a within-round controlled contrast, live runtime parameter sources,
and named preregistered readouts. Maximum challenger rounds, failure budget,
GPU-hours, and target success remain terminal regardless of this setting.

## 2. BaselineSpec: user-owned EXP-000

`configs/baselines/*.yaml` is the only editable source for the manual baseline.
It defines model, checkpoint candidates, fine-tuning method, epochs, batch size,
learning rate, and task-specific training values. `autoresearch.py init` resolves
the checkpoint and copies the source to `baseline_source.yaml`; EXP-000 is then
audited against its resolved values field by field.

## 3. Worker profile: implementation defaults

`configs/experiments/*.yaml` and `configs/base/*.yaml` configure task/model/data
adapters and search implementation. For a TaskSpec run, the compiler resolves
their `includes`, replaces any profile baseline with the selected BaselineSpec,
resolves the dataset registry, and writes `resolved_protocol.yaml`.

The resolved protocol contains hashes of TaskSpec, BaselineSpec, executable
protocol, Agent contracts, and Skills. Changing any frozen input requires a new
artifact root. Runtime code must consume the resolved protocol rather than the
editable source profile.

## Start

```powershell
python .\autoresearch.py questions
python .\autoresearch.py init --task-spec .\configs\task_specs\mstar_hivit_example.yaml
```

`init` emits the grounding request; complete it (per
`agent_requests/TTR-000-grounding-request.yaml`) and submit, then run the
baseline:

```powershell
python .\autoresearch.py ground --root .\auto_research\mstar_hivit_workflow_v1 `
  --report .\auto_research\mstar_hivit_workflow_v1\reports\TTR-000-grounding.yaml
python .\autoresearch.py baseline --root .\auto_research\mstar_hivit_workflow_v1
```

EXP-000 completion moves the run to `diagnosis`; run the Diagnostic Agent on
the emitted EXP-000 request and submit its analysis, then use
`prepare-strategy` and run a challenger with both structured outputs:

```powershell
python .\autoresearch.py diagnose --root .\auto_research\mstar_hivit_workflow_v1 `
  --report .\auto_research\mstar_hivit_workflow_v1\experiments\EXP-000\diagnostic_report.yaml
python .\autoresearch.py prepare-strategy --root .\auto_research\mstar_hivit_workflow_v1
python .\autoresearch.py run-round `
  --root <run-root> `
  --strategy-plan <strategy-plan.yaml> `
  --manifest <challenger-manifest.json>
```

Every completed experiment—EXP-000 and each challenger—ends in the `diagnosis`
phase; submit the Diagnostic Agent analysis as shown above before
`prepare-strategy` for the next round.

If diagnosis enters `research_space_expansion`, complete the emitted
`EXPANSION-xxx` request and submit it before preparing another strategy:

```powershell
python .\autoresearch.py expand --root <run-root> --report <expansion-report.yaml>
```

Personal paths belong in the dataset registry or an untracked local profile.
Do not use CLI overrides to mutate a frozen TaskSpec run.

For an older root that has `state.json` but no `workflow_state.json`, `status`
returns a read-only `legacy_protocol` diagnostic. There is intentionally no
in-place conversion: the expansion policy, agent hashes, paired trials, and
fine-IoU preregistration must be frozen before the first round in a new root.

## Legacy profiles

Direct `run_experiment.py --config <profile>` and `autoresearch_state.py` remain
available only for explicitly requested historical reproduction. They do not
create or advance `workflow_state.json` and are not a new-run configuration
path.
