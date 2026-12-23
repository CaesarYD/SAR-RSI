"""State-machine CLI for the coding-agent AutoResearch loop.

The control-plane logic lives in :mod:`engine.state`; this file is the thin
command-line entrypoint for ``start`` / ``phase`` / ``current`` / ``job`` /
``finish-round`` / ``status``.
"""

import argparse
import json
from pathlib import Path

from engine.state import AutoResearchState, PHASES, STATUSES

def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", default="auto_research/sar_rsi_hivit_checkpoint800")
    commands = parser.add_subparsers(dest="command", required=True)

    start = commands.add_parser("start")
    start.add_argument("--objective", default="")
    start.add_argument("--target", type=float)
    start.add_argument("--config", help="Experiment YAML used to derive root and policy")
    start.add_argument("--set", dest="config_overrides", action="append", default=[])

    phase = commands.add_parser("phase")
    phase.add_argument("name", choices=sorted(PHASES))

    job = commands.add_parser("job")
    job.add_argument("--pid", required=True, type=int)
    job.add_argument("--command", dest="job_command", required=True)
    job.add_argument("--log", required=True)
    current = commands.add_parser("current")
    current.add_argument("--manifest", required=True)
    current.add_argument("--fingerprint", required=True)
    current.add_argument("--plugin-file", action="append", default=[])
    current.add_argument("--strategy-family", default="")
    current.add_argument("--hypothesis-id", default="")

    job.add_argument("--fingerprint", default="")

    finish = commands.add_parser("finish-round")
    finish.add_argument("--metric", type=float)
    finish.add_argument("--summary", default="")
    finish.add_argument("--failed", action="store_true")
    finish.add_argument("--validate-evidence", action="store_true")
    finish.add_argument("--round-summary")
    finish.add_argument("--analysis")
    finish.add_argument("--research-memory")

    status = commands.add_parser("status")
    status.add_argument("value", nargs="?", choices=sorted(STATUSES))
    status.add_argument("--reason", default="")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if (args.command == "start" and not args.config
            and not (Path(args.root) / "state.json").exists()):
        raise ValueError("Starting a new AutoResearch run requires --config <profile>")
    policy, protocol_hash = None, None
    if args.command == "start" and args.config:
        from engine.config import load_experiment_config, research_policy_from_config
        config = load_experiment_config(args.config, args.config_overrides)
        policy = research_policy_from_config(config)
        protocol_hash = config["protocol_hash"]
        if args.root == "auto_research/sar_rsi_hivit_checkpoint800":
            args.root = str((config.get("artifacts") or {}).get("root", args.root))
    store = AutoResearchState(args.root, policy=policy, protocol_hash=protocol_hash)
    if args.command == "start":
        state = store.start(args.objective, args.target)
    elif args.command == "phase":
        state = store.transition(args.name)
    elif args.command == "job":
        state = store.set_job(args.pid, args.job_command, args.log, args.fingerprint)
    elif args.command == "current":
        state = store.set_current(
            args.manifest, args.fingerprint, args.plugin_file,
            args.strategy_family, args.hypothesis_id)
    elif args.command == "finish-round":
        state = store.finish_round(
            args.metric, args.summary, args.failed, args.validate_evidence,
            args.round_summary, args.analysis, args.research_memory)
    elif args.command == "status":
        state = store.set_status(args.value, args.reason)
    else:
        state = store.load()
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
