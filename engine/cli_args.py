"""CLI argument definitions for the classification entrypoint.

Kept separate from ``main_tune.py`` so the training loop stays free of
argparse details and ``run_experiment.py`` can reuse the parser.
"""

import argparse

from util.datasets_for_tune import DEFAULT_RESEARCH_VALIDATION_SOURCE

def get_args_parser():
    parser = argparse.ArgumentParser('MAE fine-tuning for image classification', add_help=False)
    parser.add_argument('--config', default=None,
                        help='Versioned experiment YAML; use --set for auditable overrides')
    parser.add_argument('--set', dest='config_overrides', action='append', default=[],
                        help='Config override in dotted.path=value form (repeatable)')
    parser.add_argument('--task_plugin', default='image_classification',
                        help='Registered task plugin; classification is the legacy default')
    parser.add_argument('--batch_size', default=25, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=30, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='hivit_base', type=str, metavar='MODEL',
                        choices=['hivit_base', 'vit_base_patch16', 'vit_base_patch16_convstem',
                                 'vit_large_patch16', 'vit_huge_patch14'],
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--drop_path', type=float, default=0.0, metavar='PCT',
                        help='Drop path rate (protocol baseline: disabled)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='weight decay')

    parser.add_argument('--lr', type=float, default=1e-3, metavar='LR',
                        help='absolute learning rate (protocol baseline: 1e-3)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=1.0,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=0.0, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=1, metavar='N',
                        help='epochs to warmup LR')
    parser.add_argument('--warmup_type', default='constant',
                        choices=['constant', 'linear'],
                        help='Warmup schedule type')
    parser.add_argument('--warmup_lr', type=float, default=1e-5,
                        help='Learning rate used by constant warmup')
    parser.add_argument('--adam_beta1', type=float, default=0.9)
    parser.add_argument('--adam_beta2', type=float, default=0.95)

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT',
                        help='Color jitter factor (enabled only when not using Auto/RandAug)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.0,
                        help='Label smoothing (protocol baseline: disabled)')

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.0, metavar='PCT',
                        help='Random erase prob (protocol baseline: disabled)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params
    parser.add_argument('--finetune',
                        default='/home/xyd/project/checkpoint-800.pth',
                        help='finetune from checkpoint')
    parser.add_argument('--global_pool', default=False)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool',
                        help='Use class token instead of global pool for classification')

    # Dataset parameters
    parser.add_argument('--data_path',
                        default='/home/xyd/project/dataset',
                        type=str, help='dataset path')
    parser.add_argument('--nb_classes', default=None, type=int,
                        help='number of the classification types (auto-detected from dataset if not set)')
    parser.add_argument('--dataset_name', default='MSTAR_SOC', type=str, help='dataset name')
    parser.add_argument('--sampling_protocol', default='fewshot',
                        choices=['fewshot', 'percent'],
                        help='Per-class K-shot or legacy percentage sampling')
    parser.add_argument('--num_shots', default=1, type=int,
                        help='number of training samples per class')
    parser.add_argument('--percent', default=0.3, type=float, help='percent of train datset in each class')
    parser.add_argument('--seed', default=5, type=int)
    parser.add_argument('--train_val_split', default=0.2, type=float,
                        help='TRAIN fraction reserved for research validation')
    parser.add_argument('--mstar_center_crop', default=128, type=int)
    parser.add_argument('--sar_mean', default=0.2109, type=float)
    parser.add_argument('--sar_std', default=0.2178, type=float)
    parser.add_argument('--sar_normalize', action='store_true', default=False,
                        help='Opt in to SAR mean/std normalization (reference protocol baseline uses raw [0,1] intensities)')

    parser.add_argument('--output_dir', default='./outputs/sar_rsi_hivit',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./outputs/sar_rsi_hivit',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster validation)')
    parser.add_argument('--num_workers', default=0, type=int,
                        help='DataLoader workers (0 avoids Windows worker respawn overhead on tiny K-shot sets)')
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)
    parser.add_argument('--amp', action='store_true', default=False,
                        help='Opt in to mixed precision (reference checkpoint baseline is FP32)')
    parser.add_argument('--sync_cuda_each_step', action='store_true', default=False,
                        help='Synchronize CUDA after every batch for profiling only')

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    # Fine-tuning method arguments
    parser.add_argument('--finetune_method', default='hivit_last_n', type=str,
                        help='Fine-tuning method to use')
    parser.add_argument('--fixed_strategy_params', nargs='*', default=[],
                        help='Strategy parameter names to fix (exclude from Optuna search)')
    parser.add_argument('--augmentation_strategy', default='sar_rsi_mstar', type=str,
                        help='Registered data-augmentation component')
    parser.add_argument('--hivit_tail_blocks', default=6, type=int,
                        help='Final HiViT attention blocks to fine-tune')
    parser.add_argument('--hivit_map_pretrain_norm', action='store_true',
                        help='Map pretraining norm weights to classifier fc_norm')
    parser.add_argument('--optimization_strategy', default='standard_optimizer_cosine', type=str,
                        help='Registered optimizer and learning-rate component')
    parser.add_argument('--loss_regularization_strategy', default='standard_classification', type=str,
                        help='Registered loss and regularization component')

    # SAR-specific augmentation
    parser.add_argument('--speckle_noise', type=float, default=0.0,
                        help='Speckle noise strength for SAR augmentation (0.0 = disabled)')
    parser.add_argument('--focal_loss_gamma', type=float, default=0.0,
                        help='Focal loss gamma (0 = standard cross-entropy, 2 = standard focal loss)')
    parser.add_argument('--unfreeze_selected_blocks', action='store_true', default=False,
                        help='Unfreeze selected blocks alongside LoRA (for block_sel methods)')
    parser.add_argument('--tta', action='store_true', default=False,
                        help='Enable Test-Time Augmentation during evaluation')
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='LoRA rank (default: 8)')
    parser.add_argument('--lora_alpha', type=float, default=16.0,
                        help='LoRA alpha scaling factor (default: 16.0)')
    parser.add_argument('--lora_dropout', type=float, default=0.0,
                        help='LoRA dropout rate (default: 0.0)')
    parser.add_argument('--prompt_dropout_rate', type=float, default=0.0,
                        help='Prompt dropout rate for lora_vpt (default: 0.0)')
    parser.add_argument('--deep_shallow', action='store_true', default=False,
                        help='Use deep VPT prompts (every layer) instead of shallow (first only)')
    parser.add_argument('--lora_mlp', action='store_true', default=False,
                        help='Also apply LoRA to MLP layers (fc1, fc2) in selected blocks')
    parser.add_argument('--vpt_num_tokens', type=int, default=8,
                        help='VPT number of prompt tokens (default: 8)')
    parser.add_argument('--vpt_deep', action='store_true', default=False,
                        help='VPT deep mode: prompts at every layer (default: shallow)')
    parser.add_argument('--vpt_dropout', type=float, default=0.0,
                        help='VPT prompt dropout rate (default: 0.0)')
    parser.add_argument('--adapter_reduction', type=int, default=4,
                        help='Adapter bottleneck reduction factor (default: 4)')
    parser.add_argument('--adapter_init_scale', type=float, default=0.5,
                        help='Adapter initialization scale (default: 0.5)')
    parser.add_argument('--num_unfreeze_layers', type=int, default=3,
                        help='Number of last transformer blocks to unfreeze for partial_layer (default: 3)')
    parser.add_argument('--sar_rotation', type=float, default=0,
                        help='Random rotation degrees for SAR augmentation (0 = disabled, 180 = full rotation)')
    parser.add_argument('--sar_vflip', action='store_true', default=False,
                        help='Enable random vertical flip for SAR augmentation')
    parser.add_argument('--sar_intensity', type=float, default=0.0,
                        help='SAR intensity jitter strength (brightness/contrast, 0 = disabled)')
    parser.add_argument('--sar_blur_p', type=float, default=0.0,
                        help='Probability of Gaussian blur for SAR augmentation (0 = disabled)')

    # Optimizer choice
    parser.add_argument('--optimizer', default='adamw', type=str,
                        choices=['adamw', 'sgd', 'radam'],
                        help='Optimizer: adamw, sgd with momentum, or RAdam (Rectified Adam)')

    # Optuna mode arguments
    parser.add_argument('--mode', default='manual', type=str,
                        choices=['manual', 'optuna', 'champion_challenger', 'smoke'],
                        help='Run mode: manual (default training), optuna (hyperparameter search), '
                             'champion_challenger (iterative research round), or smoke '
                             '(one-batch task verification)')
    parser.add_argument('--n_trials', default=50, type=int,
                        help='Number of Optuna trials')
    parser.add_argument('--pruner', default='median', type=str,
                        choices=['median', 'successive', 'none'],
                        help='Optuna pruner type')
    parser.add_argument('--sampler', default='tpe', type=str,
                        choices=['tpe', 'random'],
                        help='Optuna sampler type')
    parser.add_argument('--study_name', default=None, type=str,
                        help='Optuna study name (auto-generated if not set)')
    parser.add_argument('--optuna_storage',
                        default='sqlite:///auto_research/sar_rsi_hivit_checkpoint800/optuna.db', type=str,
                        help='Optuna storage URL')
    parser.add_argument('--results_file',
                        default='./auto_research/sar_rsi_hivit_checkpoint800/results.tsv',
                        help='Auxiliary experiment result index')
    parser.add_argument('--eval_every', default=30, type=int,
                        help='Evaluate every N epochs (used by Optuna pruning)')

    parser.add_argument('--optuna_stagnation_patience', default=6, type=int,
                        help='Stop after this many completed trials without a material gain; 0 disables')
    parser.add_argument('--optuna_min_trials_before_stop', default=12, type=int,
                        help='Minimum completed trials before study-level stagnation stopping')
    parser.add_argument('--optuna_stagnation_min_gain', default=0.1, type=float,
                        help='Accuracy-point gain required to reset Optuna stagnation')

    # Cosine warm restarts (SGDR) arguments
    parser.add_argument('--cosine_restarts', action='store_true', default=False,
                        help='Enable cosine annealing with warm restarts (SGDR)')
    parser.add_argument('--restart_period', type=int, default=50,
                        help='Initial restart period T_0 in epochs (default: 50)')
    parser.add_argument('--restart_mult', type=float, default=2.0,
                        help='Restart period multiplier T_mult (default: 2.0)')

    # Champion-challenger research arguments
    parser.add_argument('--strategy_manifest', default=None, type=str,
                        help='Task-aware challenger manifest (required from round 001)')
    parser.add_argument('--research_memory_file',
                        default='./auto_research/sar_rsi_hivit_checkpoint800/research_memory.json', type=str,
                        help='Persistent champion and round evidence')
    parser.add_argument('--research_artifact_dir',
                        default='./auto_research/sar_rsi_hivit_checkpoint800', type=str,
                        help='Independent and distilled challenger checkpoints')
    parser.add_argument(
        '--research_validation_source',
        default=DEFAULT_RESEARCH_VALIDATION_SOURCE,
        choices=['train_holdout', 'test'],
        help='Validation source for Optuna/admission/promotion. Defaults to '
             'DEFAULT_RESEARCH_VALIDATION_SOURCE in util/datasets_for_tune.py. '
             'TaskSpec runs pin this value in resolved_protocol.yaml; direct '
             'legacy runs may select train_holdout explicitly.')
    parser.add_argument('--research_trials', default=0, type=int,
                        help='Total Optuna budget; 0 scales automatically with search dimensions')
    parser.add_argument('--collab_epochs', default=30, type=int,
                        help='Full-batch soft-distillation epochs after admission')
    parser.add_argument('--collaboration_mode', default='auto',
                        choices=['always', 'never', 'auto'],
                        help='User policy for collaboration after independent search')
    parser.add_argument('--max_collaboration_rounds', default=-1, type=int,
                        help='Maximum outer rounds allowed to enter collaboration; -1 is unlimited')
    parser.add_argument('--collab_distill_weight', default=0.15, type=float,
                        help='Baseline Optuna trial soft-distillation weight')
    parser.add_argument('--collab_temperature', default=3.0, type=float,
                        help='Baseline Optuna trial distillation temperature')
    parser.add_argument('--collab_trials', default=6, type=int,
                        help='Total persistent alpha/T Optuna budget; 0 uses the fixed baseline')
    parser.add_argument('--collab_top_k', default=0, type=int,
                        help='Deprecated and ignored; the best search trial is used directly')
    parser.add_argument('--collab_repeats', default=0, type=int,
                        help='Deprecated and ignored; no post-search reruns are performed')
    parser.add_argument('--collab_min_mean_gain', default=0.2, type=float,
                        help='Best-trial gain over the independent challenger required for promotion')
    parser.add_argument(
        '--collab_alpha_choices', nargs='+', type=float,
        default=[0.0, 0.05, 0.10, 0.15, 0.25, 0.40],
        help='Categorical soft-distillation weights searched by Optuna')
    parser.add_argument(
        '--collab_temperature_choices', nargs='+', type=float,
        default=[1.0, 2.0, 3.0, 4.0, 6.0],
        help='Categorical distillation temperatures searched by Optuna')
    parser.add_argument('--collab_lr_scale', default=0.1, type=float,
                        help='Learning-rate multiplier for full soft distillation')
    parser.add_argument('--collab_hard_update_interval', default=5, type=int,
                        help='Deprecated and ignored; soft distillation uses every sample')
    parser.add_argument('--collab_pilot_epochs', default=0, type=int,
                        help='Deprecated and ignored; distillation always runs the full budget')
    parser.add_argument('--collab_pilot_min_gain', default=0.2, type=float,
                        help='Deprecated and ignored; retained for command compatibility')
    parser.add_argument('--enable_collaboration_gate', action='store_true', default=True,
                        help='Deprecated compatibility flag; auto mode evaluates the admission evidence')
    parser.add_argument('--disable_collaboration_gate', action='store_false',
                        dest='enable_collaboration_gate',
                        help='Deprecated compatibility flag; prefer --collaboration_mode always')
    parser.add_argument('--admission_max_accuracy_gap', default=3.0, type=float,
                        help='Maximum accuracy gap when collaboration gate is enabled')
    parser.add_argument('--admission_min_disagreement', default=0.25, type=float,
                        help='Deprecated; retained for command compatibility')
    parser.add_argument('--admission_max_disagreement', default=0.25, type=float,
                        help='Deprecated; retained for command compatibility')
    parser.add_argument('--admission_min_oracle_gain', default=1.2, type=float,
                        help='Minimum oracle gain when collaboration gate is enabled')
    parser.add_argument('--admission_min_bidirectional_count', default=10, type=int,
                        help='Minimum unique-correct samples per direction when gate is enabled')
    parser.add_argument('--admission_min_kl_divergence', default=1.00, type=float,
                        help='Cold-start symmetric-KL floor when gate is enabled')
    parser.add_argument('--admission_min_js_divergence', default=1.00, type=float,
                        help='Cold-start temperature-scaled JS floor when gate is enabled')
    parser.add_argument('--admission_min_feature_distance', default=1.00, type=float,
                        help='Cold-start minimum feature distance (1-CKA) when gate is enabled')
    parser.add_argument('--admission_representation_quantile', default=0.50, type=float,
                        help='Historical JS/CKA percentile when gate is enabled')
    parser.add_argument('--admission_min_representation_history', default=10, type=int,
                        help='Historical pairs required before using relative diversity gate')
    parser.add_argument('--champion_min_improvement', default=0.0, type=float,
                        help='Minimum validation gain required to replace the champion')

    # Detection task arguments
    parser.add_argument('--detection_train_ann', default=None, type=str,
                        help='Detection training annotation file (COCO JSON)')
    parser.add_argument('--detection_val_ann', default=None, type=str,
                        help='Detection validation annotation file (COCO JSON)')
    parser.add_argument('--detection_img_dir', default=None, type=str,
                        help='Detection image directory (contains split folders)')
    parser.add_argument('--detection_train_percent', default=None, type=float,
                        help='Deterministic fraction of the detection training '
                             'set to keep (0<p<1; like the classification '
                             'percent protocol). None = full training set')
    parser.add_argument('--det_min_size', default=None, type=int,
                        help='Detection image min size (keep-ratio resize)')
    parser.add_argument('--det_max_size', default=None, type=int,
                        help='Detection image max size (keep-ratio resize)')
    parser.add_argument('--det_patch_size', default=16, type=int,
                        help='Detection backbone patch size')
    parser.add_argument('--det_window_size', default=14, type=int,
                        help='Detection backbone window attention size')
    parser.add_argument('--primary_metric', default=None, type=str,
                        help='Primary evaluation metric name (e.g. bbox_mAP)')

    return parser
