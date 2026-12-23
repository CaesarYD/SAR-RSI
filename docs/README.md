# Documentation Map

## Start and configure

- [Configuration](configuration.md): profiles, path handling, overrides and
  protocol identity.
- [SAR-RSI task constraints](tasks/sar_rsi-hivit-soc.md): current SOC task,
  data policy and fixed baseline.
- [FUSAR-Ship task constraints](tasks/sar_rsi-fusar-ship.md): ship-scene
  classification dataset, percent-subset policy and fixed ViT-B baseline.
- [SSDD detection protocol](tasks/sar_rsi-ssdd.md): ViTDet-style detector,
  dataset, recipe, and champion-challenger behavior.

## Run research

- [TaskSpec AutoResearch workflow](research/task-spec-workflow.md)
- [Agent role contracts](../.claude/agents/README.md)
- [Artifacts and records](research/artifacts-and-records.md)

## Extend the engine

- [Task-aware strategy-space contract](architecture/four-space-contract.md)
- [Strategy implementation](architecture/strategy-implementation.md)
- [Task plugin and detection-head contract](architecture/task-plugin-contract.md)
- [Classification challenger manifest template](templates/challenger-manifest.json)
- [Detection five-space manifest template](templates/detection-challenger-manifest.json)
- [Strategy Plan template](templates/strategy-plan.yaml)
