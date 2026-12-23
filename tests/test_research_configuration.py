import unittest
from unittest.mock import patch

from autoresearch_state import AutoResearchState
from engine.config import load_experiment_config, research_policy_from_config


class ResearchConfigurationTest(unittest.TestCase):
    def test_profile_resolves_and_has_a_stable_protocol_hash(self):
        path = "configs/experiments/sar_rsi_hivit_soc.yaml"
        first = load_experiment_config(path)
        second = load_experiment_config(path)
        self.assertEqual(first["protocol_hash"], second["protocol_hash"])
        self.assertEqual(first["task"]["plugin"], "image_classification")
        self.assertEqual(first["research"]["target_mechanism_hypotheses"], 12)

    def test_policy_is_captured_when_a_run_is_started(self):
        store = AutoResearchState(
            "unused-test-root",
            policy={
                "target_mechanism_hypotheses": 3,
                "early_stop_minimum_hypotheses": 2,
                "plateau_rounds": 2,
            },
            protocol_hash="test-protocol",
        )
        # Unit tests do not need to mutate the workspace to verify the state
        # payload. Integration runs exercise the atomic persistence path.
        with (patch.object(store, "load", return_value=None),
              patch.object(store, "save"), patch.object(store, "event")):
            state = store.start("test")
            self.assertEqual(state["requirements"]["target_mechanism_hypotheses"], 3)
            self.assertEqual(state["requirements"]["plateau_rounds"], 2)
            self.assertEqual(state["protocol_hash"], "test-protocol")

    def test_profile_policy_can_be_overridden_auditably(self):
        config = load_experiment_config(
            "configs/experiments/sar_rsi_hivit_soc.yaml",
            ["research.target_mechanism_hypotheses=15"],
        )
        self.assertEqual(research_policy_from_config(config)["target_mechanism_hypotheses"], 15)


if __name__ == "__main__":
    unittest.main()
