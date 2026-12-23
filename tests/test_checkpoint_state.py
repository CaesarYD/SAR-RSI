"""Reloaded independent and distilled checkpoints must preserve BN statistics."""
import copy
import io
import unittest

import torch
from torch import nn

from trainer.checkpoint_state import trainable_state_with_buffers
from trainer.distillation_trainer import ChampionChallengerTrainer


class CheckpointStateTest(unittest.TestCase):
    def test_checkpoint_roundtrip_preserves_predictions_and_buffer_snapshot(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 2))
        model[0].requires_grad_(False)
        original = copy.deepcopy(model)
        model.train()
        for _ in range(4):
            model(torch.arange(32, dtype=torch.float32).reshape(8, 4))
        model.eval()
        data = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        expected = model(data).detach()
        trainer = ChampionChallengerTrainer.__new__(ChampionChallengerTrainer)
        trainer.model_challenger = model
        for capture in (lambda: trainable_state_with_buffers(model), trainer._trainable_state):
            with self.subTest(capture=capture):
                state = capture()
                self.assertIn("1.running_mean", state)
                self.assertIn("1.running_var", state)
                self.assertIn("1.num_batches_tracked", state)
                self.assertNotIn("0.weight", state)
                restored = copy.deepcopy(original).eval()
                saved = io.BytesIO()
                torch.save(state, saved)
                saved.seek(0)
                restored.load_state_dict(torch.load(saved, weights_only=True), strict=False)
                torch.testing.assert_close(restored(data), expected, rtol=0, atol=0)
                before = state["1.running_mean"].clone()
                model[1].running_mean.add_(1)
                torch.testing.assert_close(state["1.running_mean"], before)
                model[1].running_mean.copy_(before)
