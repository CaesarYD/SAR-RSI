import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from engine.agent_contracts import (
    AGENT_CONTRACTS,
    SKILL_CONTRACTS,
    contract_snapshot,
    missing_contracts,
)
from engine.memory import ResearchMemory
from engine.orchestrator import (
    AdmissionThresholds,
    assess_collaboration,
    baseline_parameters,
)
from engine.stop_policy import directed_gain, evaluate_stop_policy
from engine.strategy_plan import load_strategy_plan
from engine.task_spec import compile_task_spec, load_baseline_spec
from engine.workflow import AutoResearchWorkflow, WorkflowError
from tasks.detection.orchestrator import detection_baseline_parameters


class StopPolicyTest(unittest.TestCase):
    def setUp(self):
        self.policy = {
            "min_completed_challenger_rounds": 3,
            "max_completed_challenger_rounds": 8,
            "target_gain_over_baseline": 0.02,
            "meaningful_gain": 0.002,
            "plateau_patience": 3,
            "max_failures": 2,
        }

    def test_fraction_metric_uses_fraction_gain(self):
        decision = evaluate_stop_policy(
            0.57, 0.591, [0.575, 0.582, 0.591], 0, self.policy,
            direction="maximize")
        self.assertTrue(decision.stop)
        self.assertEqual(decision.status, "success")
        self.assertAlmostEqual(decision.gain_over_baseline, 0.021)

    def test_minimize_direction(self):
        self.assertAlmostEqual(directed_gain(0.8, 1.0, "minimize"), 0.2)

    def test_minimum_rounds_prevents_early_success(self):
        decision = evaluate_stop_policy(
            0.57, 0.60, [0.60], 0, self.policy, direction="maximize")
        self.assertFalse(decision.stop)

    def test_expansion_epoch_resets_only_plateau_window(self):
        decision = evaluate_stop_policy(
            0.57, 0.575, [0.571, 0.572, 0.573, 0.574, 0.575], 0,
            self.policy, direction="maximize",
            plateau_metrics=[0.573, 0.5731, 0.5732])
        self.assertFalse(decision.stop)
        self.assertEqual(decision.completed_rounds, 5)
        self.assertEqual(decision.plateau_rounds, 2)

    def test_hard_round_budget_wins_over_saturation(self):
        decision = evaluate_stop_policy(
            0.57, 0.575, [0.571] * 8, 0, self.policy,
            direction="maximize")
        self.assertTrue(decision.stop)
        self.assertEqual(decision.status, "budget_exhausted")


class CollaborationPolicyTest(unittest.TestCase):
    def setUp(self):
        self.diversity = {
            "disagreement": {"disagreement_rate": 0.2,
                             "a_correct_b_wrong": 4, "a_wrong_b_correct": 4},
            "oracle_gain": 0.5, "kl_divergence": 0.2,
            "js_divergence": 0.02, "feature_distance": 0.2,
            "feature_cka": 0.8,
        }

    def test_never_is_hard_user_gate(self):
        result = assess_collaboration(
            90, 89, self.diversity, AdmissionThresholds(), mode="never")
        self.assertFalse(result["admitted"])
        self.assertEqual(result["decision"], "user_disabled")

    def test_always_runs_after_compatibility_layer(self):
        result = assess_collaboration(
            90, 70, self.diversity, AdmissionThresholds(), mode="always")
        self.assertTrue(result["admitted"])

    def test_auto_honors_strategy_skip(self):
        result = assess_collaboration(
            90, 89, self.diversity, AdmissionThresholds(), mode="auto",
            strategy_recommendation="skip")
        self.assertFalse(result["admitted"])
        self.assertEqual(result["decision"], "strategy_declined")


class TaskSpecWorkflowTest(unittest.TestCase):
    def test_all_agent_role_contracts_exist(self):
        self.assertEqual(missing_contracts(), [])
        self.assertEqual(
            set(AGENT_CONTRACTS),
            {"coordinator", "grounding", "strategy", "experiment", "diagnostic",
             "research_expansion"})
        self.assertEqual(set(SKILL_CONTRACTS), {"autoresearch", "monitor", "optuna"})
        for group in contract_snapshot().values():
            for contract in group.values():
                self.assertNotEqual(contract["sha256"], "missing")

    def _fixture(self, root: Path):
        dataset = root / "dataset"
        for split in ("TRAIN", "TEST"):
            target = dataset / split / "class_a"
            target.mkdir(parents=True)
            (target / "sample.bin").write_bytes(b"sample")
        checkpoint = root / "checkpoint.pth"
        checkpoint.write_bytes(b"checkpoint")
        catalogue = root / "catalog.yaml"
        catalogue.write_text(yaml.safe_dump({"datasets": {"DEMO": {
            "task": "image_classification", "format": "image_folder",
            "locations": [str(dataset)]}}}), encoding="utf-8")
        baseline = root / "baseline.yaml"
        baseline.write_text(yaml.safe_dump({"schema_version": 1, "baseline": {
            "id": "manual-v1", "mode": "train_from_pretrained",
            "model": "hivit_base", "finetune_method": "hivit_last_n",
            "finetune": str(checkpoint), "epochs": 2, "batch_size": 1,
            "lr": 0.001, "augmentation_strategy": "sar_rsi_mstar",
            "optimization_strategy": "standard_optimizer_cosine",
            "loss_regularization_strategy": "standard_classification"}}),
            encoding="utf-8")
        profile = root / "profile.yaml"
        profile.write_text(yaml.safe_dump({
            "schema_version": 1, "task": {"plugin": "image_classification"},
            "dataset": {"name": "DEMO", "root": str(dataset), "num_shots": 1,
                        "sampling_protocol": "fewshot"},
            "model": {"name": "hivit_base", "input_size": 224},
            "assets": {"pretrained": {"id": "demo", "path": str(checkpoint)}},
            "baseline": {"placeholder": True},
            "research": {"challenger_trials": 1},
            "artifacts": {"root": str(root / "old")}}), encoding="utf-8")
        task = root / "task.yaml"
        task.write_text(yaml.safe_dump({
            "schema_version": 1, "name": "demo", "objective": "improve demo",
            "experiment_profile": str(profile), "baseline_file": str(baseline),
            "dataset": {"id": "DEMO", "registry": str(catalogue),
                        "train_fraction": 1.0,
                        "validation": {"source": "train_holdout", "fraction": 0.2},
                        "test": {"final_only": True}},
            "metric": {"name": "top1_accuracy", "direction": "maximize",
                       "scale": "percentage"},
            "stopping": {"min_completed_challenger_rounds": 2,
                         "max_completed_challenger_rounds": 4,
                         "target_gain_over_baseline": 1.0,
                         "meaningful_gain": 0.2, "plateau_patience": 2,
                         "max_failures": 2},
            "collaboration": {"mode": "auto", "search_trials": 1,
                              "training_epochs": 1, "max_collaboration_rounds": 1},
            "compute": {"total_gpus": 0, "gpus_per_trial": 0,
                        "max_parallel_trials": 1, "max_gpu_hours": 1,
                        "job_timeout_minutes": 5},
            "artifacts": {"root": str(root / "run")}}), encoding="utf-8")
        return task

    def test_compilation_replaces_inline_baseline_and_locks_hashes(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            task = self._fixture(Path(temporary))
            spec, baseline, protocol = compile_task_spec(task)
            self.assertEqual(protocol["baseline"]["id"], "manual-v1")
            self.assertEqual(protocol["artifacts"]["layout"], "v2")
            self.assertEqual(protocol["dataset"]["name"], "DEMO")
            self.assertTrue(protocol["baseline_hash"])
            self.assertIn("contracts", protocol)
            self.assertEqual(protocol["research"]["max_collaboration_rounds"], 1)
            self.assertEqual(load_baseline_spec(baseline["source"])["baseline"]["epochs"], 2)

    def test_strategy_plan_template_matches_manifest_research_contract(self):
        manifest = json.loads(
            Path("docs/templates/challenger-manifest.json").read_text(encoding="utf-8"))
        plan = load_strategy_plan(
            "docs/templates/strategy-plan.yaml", "EXP-001", manifest["research"])
        self.assertEqual(plan["hypothesis_id"], manifest["research"]["hypothesis_id"])

    def test_contract_drift_blocks_an_initialized_run(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            task = self._fixture(Path(temporary))
            workflow = AutoResearchWorkflow.initialize(task)
            with patch("engine.workflow.contract_snapshot", return_value={}):
                with self.assertRaises(WorkflowError):
                    workflow._inputs()

    def test_baseline_audit_records_critical_manual_fields(self):
        from argparse import Namespace

        classification = baseline_parameters(Namespace(
            finetune_method="hivit_last_n", clip_grad=1.0))
        detection = detection_baseline_parameters(Namespace(
            finetune_method="full", clip_grad=1.0))
        self.assertEqual(classification["finetune_method"], "hivit_last_n")
        self.assertEqual(detection["clip_grad"], 1.0)

    @staticmethod
    def _write_grounding_analysis(path: Path):
        path.write_text(yaml.safe_dump({
            "schema_version": 1, "report_id": "TTR-000",
            "dataset_profile": "DEMO image-folder dataset with a TRAIN split.",
            "model_profile": "hivit_base from the demo checkpoint.",
            "domain_gap": "Fixture pretraining origin is unverified.",
            "data_regime": "Few-shot classification with a 20% holdout.",
            "task_difficulty": "Synthetic protocol fixture; no real ambiguity.",
            "compute_constraints": "CPU-only single job in tests.",
            "conclusion": "EXP-000 is technically grounded on this fixture.",
        }, sort_keys=False), encoding="utf-8")

    @staticmethod
    def _write_diagnostic_analysis(path: Path, experiment_id: str,
                                   outcome: str = "Hypothesis was reproduced.",
                                   guidance: str = "Continue with the next bounded mechanism."):
        path.write_text(yaml.safe_dump({
            "schema_version": 1, "experiment_id": experiment_id,
            "hypothesis_outcome": outcome,
            "evidence": [f"{experiment_id} completed with a recorded metric."],
            "champion_assessment": "Champion unchanged or updated per the audit.",
            "residual_gaps": ["Fixture run carries no task-level insight."],
            "next_strategy_guidance": guidance,
        }, sort_keys=False), encoding="utf-8")

    def _fabricate_memory(self, root: Path, rounds=()):
        """Record completed rounds and a champion in run-root research memory."""
        memory = ResearchMemory(str(root / "research_memory.json"))
        baseline = {"strategy": "fixture_baseline", "method": "hivit_last_n",
                    "params": {"epochs": 2, "batch_size": 1, "lr": 0.001},
                    "accuracy": 57.0, "checkpoint": str(root / "ckpt.pth"),
                    "proposal": {"fingerprint": "baseline-fixture"}}
        for round_idx, accuracy in ((0, 57.0), *rounds):
            candidate = dict(baseline) if round_idx == 0 else {
                **baseline, "strategy": f"fixture_challenger_{round_idx}",
                "accuracy": float(accuracy),
                "proposal": {"fingerprint": f"fixture-{round_idx}"}}
            memory.record_round({
                "round_idx": round_idx, "status": "completed",
                "challenger": candidate,
                "admission": None,
                "selection": {"winner": candidate["strategy"],
                              "reason": "test fixture"},
            })
            memory.promote(candidate, round_idx, "test fixture")
        return memory

    def test_initialize_emits_grounding_request_and_waits_for_submission(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            task = self._fixture(Path(temporary))
            workflow = AutoResearchWorkflow.initialize(task)
            state = workflow.store.load()
            self.assertEqual(state["phase"], "grounding_analysis")
            self.assertTrue(
                (workflow.root / "agent_requests" /
                 "TTR-000-grounding-request.yaml").is_file())
            self.assertFalse(
                (workflow.root / "reports" / "TTR-000-grounding.yaml").is_file())
            with self.assertRaises(WorkflowError):
                workflow.prepare_strategy()

    def test_submit_grounding_finalizes_ttr000_and_opens_baseline(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            task = self._fixture(Path(temporary))
            workflow = AutoResearchWorkflow.initialize(task)
            analysis = Path(temporary) / "grounding-analysis.yaml"
            self._write_grounding_analysis(analysis)
            state = workflow.submit_grounding(analysis)
            self.assertEqual(state["phase"], "baseline_ready")
            self.assertTrue(
                (workflow.root / "reports" / "TTR-000-grounding.yaml").is_file())
            self.assertTrue(
                (workflow.root / "reports" / "TTR-000-grounding.md").is_file())
            with self.assertRaises(WorkflowError):
                workflow.prepare_strategy()

    def test_submit_diagnosis_after_baseline_continues_to_strategy(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            task = self._fixture(Path(temporary))
            workflow = AutoResearchWorkflow.initialize(task)
            grounding = Path(temporary) / "grounding-analysis.yaml"
            self._write_grounding_analysis(grounding)
            workflow.submit_grounding(grounding)
            self._fabricate_memory(workflow.root)
            workflow.store.transition("diagnosis")
            request = workflow.request_diagnosis()
            self.assertEqual(
                Path(request).name, "EXP-000-diagnostic-request.yaml")
            analysis = Path(temporary) / "EXP-000-diagnosis.yaml"
            self._write_diagnostic_analysis(analysis, "EXP-000")
            state = workflow.submit_diagnosis(analysis)
            self.assertEqual(state["phase"], "awaiting_strategy")
            self.assertTrue(
                (workflow.root / "reports" / "TTR-001.yaml").is_file())

    def test_submit_diagnosis_stops_on_deterministic_success(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            task = self._fixture(Path(temporary))
            workflow = AutoResearchWorkflow.initialize(task)
            grounding = Path(temporary) / "grounding-analysis.yaml"
            self._write_grounding_analysis(grounding)
            workflow.submit_grounding(grounding)
            # Two challengers exceed the minimum; champion gain clears the target.
            self._fabricate_memory(workflow.root, rounds=((1, 59.0), (2, 61.0)))
            workflow.store.transition("diagnosis")
            analysis = Path(temporary) / "EXP-002-diagnosis.yaml"
            self._write_diagnostic_analysis(analysis, "EXP-002")
            state = workflow.submit_diagnosis(analysis)
            self.assertEqual(state["phase"], "stopped")
            self.assertEqual(state["last_decision"]["status"], "success")

    def test_diagnostic_submission_is_rejected_outside_diagnosis_phase(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            task = self._fixture(Path(temporary))
            workflow = AutoResearchWorkflow.initialize(task)
            analysis = Path(temporary) / "analysis.yaml"
            self._write_diagnostic_analysis(analysis, "EXP-000")
            with self.assertRaises(WorkflowError):
                workflow.submit_diagnosis(analysis)

    def test_saturation_routes_through_validated_research_space_expansion(self):
        with tempfile.TemporaryDirectory(dir="auto_research") as temporary:
            temporary = Path(temporary)
            task = self._fixture(temporary)
            task_payload = yaml.safe_load(task.read_text(encoding="utf-8"))
            task_payload["research_space"] = {
                "saturation_action": "expand",
                "max_expansion_cycles": 2,
                "max_families_per_expansion": 1,
                "require_controlled_contrast": False,
                "require_live_parameter_sources": False,
                "required_readouts": [],
            }
            task.write_text(yaml.safe_dump(task_payload), encoding="utf-8")
            workflow = AutoResearchWorkflow.initialize(task)
            grounding = temporary / "grounding-analysis.yaml"
            self._write_grounding_analysis(grounding)
            workflow.submit_grounding(grounding)
            self._fabricate_memory(
                workflow.root, rounds=((1, 57.05), (2, 57.10)))
            workflow.store.transition("diagnosis")
            diagnosis = temporary / "EXP-002-diagnosis.yaml"
            self._write_diagnostic_analysis(diagnosis, "EXP-002")
            state = workflow.submit_diagnosis(diagnosis)
            self.assertEqual(state["phase"], "research_space_expansion")
            self.assertEqual(
                state["last_decision"]["lifecycle_action"],
                "expand_research_space")
            self.assertTrue(Path(state["last_request"]).is_file())

            expansion = temporary / "expansion.yaml"
            expansion.write_text(yaml.safe_dump({
                "schema_version": 1,
                "expansion_id": "EXPANSION-001",
                "saturation_diagnosis": "The initial family space plateaued.",
                "space_boundary": "All registered fixture families were tested.",
                "evidence": ["TTR-003 records the deterministic plateau."],
                "exhausted_families": [],
                "expansion_rationale": "Test a new bounded causal mechanism.",
                "proposed_families": [{
                    "strategy_family": "new_fixture_mechanism",
                    "hypothesis_class": "fixture_generalization",
                    "causal_variable": "new fixture transform",
                    "rationale": "It targets the residual fixture gap.",
                    "expected_signature": "Validation improves.",
                    "falsifier": "The controlled metric does not improve.",
                }],
                "experiment_requirements": {
                    "controlled_contrast": {"enabled": False},
                    "live_parameter_sources": [],
                    "preregistered_readouts": [],
                },
            }, sort_keys=False), encoding="utf-8")
            state = workflow.submit_expansion(expansion)
            self.assertEqual(state["phase"], "awaiting_strategy")
            self.assertEqual(state["research_space"]["expansion_cycles"], 1)
            self.assertEqual(
                state["research_space"]["active_expansion"]["remaining_families"],
                ["new_fixture_mechanism"])


if __name__ == "__main__":
    unittest.main()
