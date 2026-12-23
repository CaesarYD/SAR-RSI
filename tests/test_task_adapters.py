"""Behavior tests: loss equivalence, spatial masks, minimize and managed research."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml

from engine.metrics import MetricReport, metric_value, compare_candidates
from tasks.distillation import (
    ClassificationDistillationAdapter, RegressionDistillationAdapter,
    SegmentationDistillationAdapter, TransferBatch, decide_distillation)
from tasks.registry import get_task, task_contract
from tasks.detection.distillation import DetectionFPNFeatureAdapter


class DistillationAdapterTest(unittest.TestCase):
    def test_detection_fpn_loss_aligns_levels_and_detaches_teacher(self):
        torch.manual_seed(3)
        student = {
            "0": torch.randn(2, 8, 12, 10, requires_grad=True),
            "1": torch.randn(2, 8, 6, 5, requires_grad=True),
        }
        teacher = {
            "0": torch.randn(2, 8, 10, 8, requires_grad=True),
            "1": torch.randn(2, 8, 6, 5, requires_grad=True),
        }
        result = DetectionFPNFeatureAdapter().loss_from_outputs(
            student, teacher)
        self.assertTrue(torch.isfinite(result.loss))
        self.assertEqual(result.valid_units, 2 * (12 * 10 + 6 * 5))
        self.assertEqual(set(result.terms), {"level_0", "level_1"})
        result.loss.backward()
        self.assertGreater(sum(float(x.grad.abs().sum()) for x in student.values()), 0)
        self.assertTrue(all(x.grad is None for x in teacher.values()))

    def test_detection_fpn_contract_rejects_label_or_channel_mismatch(self):
        adapter = DetectionFPNFeatureAdapter()
        signature = {"labels": [0], "num_classes": 2,
                     "feature_channels": 256}
        self.assertTrue(adapter.check_pair(signature, signature).supported)
        incompatible = adapter.check_pair(
            signature, {**signature, "feature_channels": 128})
        self.assertFalse(incompatible.supported)
        self.assertIn("incompatible_feature_channels", incompatible.reasons)

    def test_classification_preserves_full_batch_kl_and_teacher_gradient(self):
        torch.manual_seed(1)
        student = torch.randn(7, 4, requires_grad=True)
        teacher = torch.randn(7, 4, requires_grad=True)
        adapter = ClassificationDistillationAdapter()
        actual = adapter.loss_from_outputs(student, teacher, config={"temperature": 3})
        expected = F.kl_div(F.log_softmax(student / 3, -1),
                            F.softmax(teacher.detach() / 3, -1), reduction="batchmean") * 9
        torch.testing.assert_close(actual.loss, expected)
        actual.loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(float(student.grad.abs().sum()), 0)
        self.assertEqual(actual.valid_units, 7)

    def test_segmentation_ignores_masked_pixels_and_requires_alignment(self):
        torch.manual_seed(2)
        student = torch.randn(1, 3, 2, 2, requires_grad=True)
        teacher = torch.randn(1, 3, 2, 2, requires_grad=True)
        valid = torch.tensor([[[True, False], [False, True]]])
        adapter = SegmentationDistillationAdapter()
        with self.assertRaisesRegex(ValueError, "shared_grid"):
            adapter.loss_from_outputs(student, teacher, valid)
        result = adapter.loss_from_outputs(student, teacher, valid, alignment={"shared_grid": True})
        modified = teacher.detach().clone()
        modified[:, :, 0, 1] = 100
        other = adapter.loss_from_outputs(student, modified, valid, alignment={"shared_grid": True})
        torch.testing.assert_close(result.loss, other.loss)
        result.loss.backward()
        self.assertEqual(result.valid_units, 2)
        self.assertEqual(float(student.grad[:, :, 0, 1].abs().sum()), 0)
        self.assertIsNone(teacher.grad)
        empty = adapter.loss_from_outputs(student, teacher, torch.zeros_like(valid), alignment={"shared_grid": True})
        self.assertEqual(float(empty.loss.detach()), 0)

    def test_segmentation_model_backward_and_checkpoint_reload(self):
        adapter = SegmentationDistillationAdapter()
        teacher = torch.nn.Conv2d(1, 3, 1).eval().requires_grad_(False)
        student = torch.nn.Conv2d(1, 3, 1)
        teacher_before = copy.deepcopy(teacher.state_dict())
        x = torch.randn(2, 1, 3, 3)
        batch = TransferBatch(x, x, valid_mask=torch.ones(2, 3, 3, dtype=torch.bool),
                              alignment={"shared_grid": True})
        optimizer = torch.optim.SGD(student.parameters(), lr=0.05)
        for _ in range(3):
            optimizer.zero_grad()
            adapter.compute_loss(teacher, student, batch, {"temperature": 2}).loss.backward()
            optimizer.step()
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, teacher_before[key])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pth"
            torch.save(student.state_dict(), path)
            restored = torch.nn.Conv2d(1, 3, 1)
            restored.load_state_dict(torch.load(path, weights_only=True))
            torch.testing.assert_close(student(x), restored(x))

    def test_compatibility_overrides_always_but_missing_evidence_is_not_zero(self):
        adapter = RegressionDistillationAdapter()
        teacher = {"outputs": [0], "unit": "meter"}
        bad = adapter.check_pair(teacher, {"outputs": [0], "unit": "second"})
        policy = {"mode": "always", "training_epochs": 1, "max_collaboration_rounds": 1}
        with self.assertRaisesRegex(ValueError, "incompatible"):
            decide_distillation(bad, policy)
        self.assertEqual(decide_distillation(bad, {**policy, "on_incompatible": "skip"})["decision"], "incompatible")
        good = adapter.check_pair(teacher, teacher)
        self.assertTrue(decide_distillation(good, policy)["admitted"])
        self.assertEqual(decide_distillation(good, {**policy, "mode": "auto"})["decision"], "evidence_unavailable")
        self.assertFalse(decide_distillation(good, policy, rounds_used=1)["admitted"])

    def test_metric_protocol_and_legacy_read(self):
        def candidate(value, **kwargs):
            return {"metric": MetricReport("rmse", value, "minimize", **kwargs).as_dict()}
        self.assertTrue(compare_candidates(candidate(0.2), candidate(0.4)))
        self.assertFalse(compare_candidates(candidate(0.5), candidate(0.4)))
        self.assertEqual(metric_value({"accuracy": 0.4}), 0.4)
        with self.assertRaisesRegex(ValueError, "unit"):
            compare_candidates(candidate(0.2, unit="m"), candidate(0.4, unit="s"))
        with self.assertRaises(ValueError):
            MetricReport("rmse", float("nan"), "minimize")

    def test_multiview_requires_explicit_batch_alignment(self):
        adapter = RegressionDistillationAdapter()
        with self.assertRaisesRegex(ValueError, "TransferBatch"):
            adapter.build_batch((torch.zeros(2, 1), torch.ones(2, 1), torch.zeros(2), [0, 1]))


class ManagedRegressionTest(unittest.TestCase):
    def fixture(self, root):
        dataset = root / "data"
        dataset.mkdir()
        for name, xs in (("train", [-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2]),
                         ("validation", [-1.8, -1.2, -.7, .2, .8, 1.3, 1.8])):
            (dataset / f"{name}.json").write_text(
                json.dumps({"x": [[x] for x in xs], "y": [[x*x] for x in xs]}), encoding="utf-8")
        def write(name, payload):
            path = root / name
            path.write_text(yaml.safe_dump(payload), encoding="utf-8")
            return str(path)
        catalogue = write("catalog.yaml", {"datasets": {"TOY": {
            "task": "regression", "locations": [str(dataset)]}}})
        baseline = write("baseline.yaml", {"schema_version": 1, "baseline": {
            "id": "linear", "mode": "train_from_scratch", "model": "linear",
            "finetune_method": "full", "epochs": 5, "batch_size": 9, "lr": 0.03}})
        profile = write("profile.yaml", {"schema_version": 1, "task": {"plugin": "regression"},
            "dataset": {"name": "TOY", "root": str(dataset)},
            "training": {"epochs": 40}, "research": {"challenger_trials": 2},
            "runtime": {"device": "cpu", "seed": 7}})
        return write("task.yaml", {"schema_version": 1, "name": "regression-integration",
            "objective": "Test nonlinear regression transfer", "experiment_profile": profile,
            "baseline_file": baseline, "dataset": {"id": "TOY", "registry": catalogue,
                "validation": {"source": "validation"}, "test": {"final_only": True}},
            "metric": {"name": "rmse", "direction": "minimize", "scale": "raw", "unit": "m"},
            "stopping": {"min_completed_challenger_rounds": 1, "max_completed_challenger_rounds": 2,
                "target_gain_over_baseline": 0.001, "meaningful_gain": 0.001,
                "plateau_patience": 2, "max_failures": 2},
            "collaboration": {"mode": "always", "adapter": "regression_output_mse",
                "search_trials": 2, "training_epochs": 4, "max_collaboration_rounds": 1,
                "weight_choices": [0, 0.15]},
            "compute": {"total_gpus": 0, "gpus_per_trial": 0, "max_parallel_trials": 1,
                "max_gpu_hours": 1, "job_timeout_minutes": 2},
            "artifacts": {"root": str(root / "run")}})

    def report(self, root, experiment):
        path = root / (experiment + "-diagnosis.yaml")
        path.write_text(yaml.safe_dump({"schema_version": 1, "experiment_id": experiment,
            "hypothesis_outcome": "Integration fixture: compare measured RMSE",
            "champion_assessment": "Use the measured directed primary metric",
            "next_strategy_guidance": "Follow deterministic stopping",
            "evidence": [f"experiments/{experiment}/round_summary.json"], "residual_gaps": []}), encoding="utf-8")
        return path

    def test_real_managed_baseline_search_distillation_diagnosis_and_restore(self):
        from engine.workflow import AutoResearchWorkflow
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workflow = AutoResearchWorkflow.initialize(self.fixture(root))
            self.assertEqual(workflow.store.load()["phase"], "grounding_analysis")
            grounding = root / "grounding.yaml"
            grounding.write_text(yaml.safe_dump({"schema_version": 1, "report_id": "TTR-000",
                **{key: "Synthetic CPU integration fixture" for key in (
                    "dataset_profile", "model_profile", "domain_gap", "data_regime",
                    "task_difficulty", "compute_constraints", "conclusion")}}), encoding="utf-8")
            workflow.submit_grounding(grounding)
            state = workflow.run_baseline(poll_seconds=.05)
            initial = metric_value(state["champion"])
            audit = json.loads((workflow.root / "experiments/EXP-000/execution_audit.json").read_text())
            self.assertEqual(audit["status"], "passed")
            workflow.submit_diagnosis(self.report(root, "EXP-000"))
            request = yaml.safe_load(workflow.prepare_strategy().read_text())
            self.assertIn("regression_output_mse", request["task_capabilities"]["distillation_adapters"])
            manifest = json.loads(Path("docs/templates/task-challenger-manifest.json").read_text())
            path = root / "challenger.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            research = manifest["research"]
            plan = {"schema_version": 1, "experiment_id": "EXP-001", "evidence": ["EXP-000"],
                    **{k: research[k] for k in ("hypothesis_id", "strategy_family", "strategy_mode", "expected_signature", "falsifier")},
                    "causal_mechanism": research["causal_variable"],
                    "collaboration": {"recommendation": research["collaboration_recommendation"],
                                      "diversity_hypothesis": research["diversity_hypothesis"]}}
            plan_path = root / "plan.yaml"
            plan_path.write_text(yaml.safe_dump(plan), encoding="utf-8")
            state = workflow.run_challenger(path, plan_path, poll_seconds=.05)
            self.assertEqual(state["phase"], "diagnosis", state)
            self.assertLess(metric_value(state["champion"]), initial)
            final = workflow.submit_diagnosis(self.report(root, "EXP-001"))
            self.assertEqual(final["status"], "success")
            experiment = workflow.root / "experiments/EXP-001"
            search = json.loads((experiment / "distillation_search/search.json").read_text())
            self.assertEqual(search["direction"], "minimize")
            self.assertEqual({t["parameters"]["weight"] for t in search["trials"]}, {0.0, .15})
            self.assertEqual(search["selected_trial"], min(search["trials"], key=lambda t: t["value"])["number"])
            task = get_task("regression")
            model = task.restore(final["champion"]["checkpoint"])
            config = workflow._inputs()[2]
            report = task.evaluate(model, task.validation_loader(config), config)
            self.assertAlmostEqual(report.primary_value, metric_value(final["champion"]), places=6)
            self.assertNotIn("accuracy", final["champion"])
            before = copy.deepcopy(task_contract("regression"))
            with patch("tasks.registry.task_contract", return_value={**before, "changed": True}):
                with self.assertRaisesRegex(Exception, "contracts changed"):
                    workflow._inputs()

    def test_manifest_ownership_and_task_identity(self):
        from tasks.strategy_schema import validate_task_manifest
        from engine.proposer import CompositeProposalError
        task = get_task("regression")
        payload = json.loads(Path("docs/templates/task-challenger-manifest.json").read_text())
        validated = validate_task_manifest(payload, task)
        self.assertEqual(set(validated.components), {"model", "optimization"})
        invalid = copy.deepcopy(payload)
        invalid["components"]["model"]["fixed_parameters"]["unused"] = 1
        with self.assertRaises(CompositeProposalError):
            validate_task_manifest(invalid, task)

    def test_reference_task_spec_and_data_preflight(self):
        from engine.task_spec import compile_task_spec
        spec, baseline, config = compile_task_spec("configs/task_specs/regression_cpu_example.yaml")
        self.assertEqual(baseline["baseline"]["mode"], "train_from_scratch")
        self.assertEqual(config["evaluation"]["direction"], "minimize")
        self.assertTrue(all(get_task("regression").preflight(config).values()))
        self.assertEqual(config["collaboration"]["weight_choices"], [0.0, 0.15])


if __name__ == "__main__":
    unittest.main()
