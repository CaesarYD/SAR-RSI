# SAR-ACD

Use `configs/task_specs/sar_acd_p30_example.yaml`.
30% per-class TRAIN, complementary TRAIN validation, seed 2.
ViT-B full fine-tuning, 100 epochs, batch 100, LR 7.81e-5, FP32.
Server asset: `/home/xyd/project/refined_checkpoint-80.pth`.
Training follows the seed and data split declared in the TaskSpec.
