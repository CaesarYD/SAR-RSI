from types import SimpleNamespace
from pathlib import Path
import unittest

from strategies.components import HiViTLastNTuning, configure_model_for_finetuning
from models.registry import (
    build_model, describe_model_capabilities, load_pretrained_checkpoint)
from util.datasets_for_tune import build_dataset_for_protocol


_PROJECT = Path(__file__).resolve().parents[3]
DATA_ROOT = str(next((path for path in (
    _PROJECT / "dataset", Path('D:/project_in_hit/project_from_myself/dataset'), Path("/home/xyd/project/dataset"))
    if path.is_dir()), Path("/home/xyd/project/dataset")))
CHECKPOINT = str(next((path for path in (
    _PROJECT / "tuning" / "checkpoint-800.pth", Path('D:/project_in_hit/project_from_myself/tuning/checkpoint-800.pth'),
    Path("/home/xyd/project/checkpoint-800.pth"))
    if path.is_file()), Path("/home/xyd/project/checkpoint-800.pth")))


def _args(**overrides):
    values = dict(
        model="hivit_base",
        input_size=224,
        nb_classes=10,
        drop_path=0.0,
        global_pool=False,
        finetune=CHECKPOINT,
        finetune_method="hivit_last_n",
        hivit_tail_blocks=6,
        hivit_map_pretrain_norm=False,
        dataset_name="MSTAR_SOC",
        data_path=DATA_ROOT,
        sampling_protocol="fewshot",
        num_shots=5,
        seed=2,
        train_val_split=0.2,
        research_validation_source="test",
        augmentation_strategy="sar_rsi_mstar",
        mstar_center_crop=128,
        sar_mean=0.2109,
        sar_std=0.2178,
        sar_normalize=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class SARRSIProtocolTest(unittest.TestCase):
    def test_soc_five_shot_is_deterministic_and_eval_reads_test(self):
        args = _args()
        train_a = build_dataset_for_protocol(True, args)
        train_b = build_dataset_for_protocol(True, args)
        test_eval = build_dataset_for_protocol(False, args)
        self.assertEqual(len(train_a), 50)
        self.assertGreater(len(test_eval), len(train_a))
        self.assertEqual(
            [row.impath for row in train_a.datas_list],
            [row.impath for row in train_b.datas_list])
        image, label = train_a[0]
        self.assertEqual(tuple(image.shape), (3, 224, 224))
        self.assertGreaterEqual(float(image.min()), 0.0)
        self.assertLessEqual(float(image.max()), 1.0)
        self.assertTrue(image[0].equal(image[1]))
        self.assertTrue(image[1].equal(image[2]))
        self.assertTrue(0 <= label < 10)

    def test_hivit_last_six_selects_only_final_attention_blocks(self):
        args = _args()
        model = build_model(args)
        self.assertEqual(model.model_family, "hivit")
        self.assertFalse(model.rpe)
        capabilities = describe_model_capabilities(model)
        self.assertEqual(capabilities["num_blocks"], 30)
        self.assertEqual(capabilities["patch_merge_indices"], [4, 9])
        self.assertEqual(
            capabilities["attention_block_indices"], list(range(10, 30)))
        HiViTLastNTuning(model, args).configure()
        self.assertEqual(
            model.tuned_attention_block_indices, tuple(range(24, 30)))
        self.assertTrue(all(
            not parameter.requires_grad
            for parameter in model.blocks[23].parameters()))
        self.assertTrue(all(
            parameter.requires_grad
            for parameter in model.blocks[24].parameters()))

    def test_checkpoint_800_strictly_matches_non_rpe_hivit(self):
        args = _args()
        model = build_model(args)
        message = load_pretrained_checkpoint(model, args)
        self.assertEqual(message.unexpected_keys, [])
        self.assertEqual(
            set(message.missing_keys), {
                "fc_norm.weight", "fc_norm.bias",
                "head.0.running_mean", "head.0.running_var",
                "head.1.weight", "head.1.bias",
            })

    def test_legacy_flat_vit_method_is_rejected_for_hivit_before_loading(self):
        args = _args(finetune_method="vpt")
        with self.assertRaisesRegex(ValueError, "not model family 'hivit'"):
            configure_model_for_finetuning(build_model(args), args)


if __name__ == "__main__":
    unittest.main()
