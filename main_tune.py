# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import datetime
import json
import numpy as np
import os
import random
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import util.lr_decay as lrd
import util.misc as misc
from util.datasets_for_tune import (
    DEFAULT_RESEARCH_VALIDATION_SOURCE, build_dataset_for_protocol)
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from models.registry import build_model
from strategies.components import (
    build_batch_mixer, build_criterion, build_optimizer,
    configure_model_for_finetuning,
)

from trainer.engine_tune import train_one_epoch, evaluate
from engine.cli_args import get_args_parser


def main(args, config_loaded=False):
    """Run image classification only.

    Task selection lives in ``run_experiment.py``. Keeping this entrypoint
    classification-only prevents accidental detection batches from entering the
    classification loss/evaluation path.
    """
    if getattr(args, "config", None) and not config_loaded:
        from engine.config import (
            apply_experiment_config, load_experiment_config)
        config = load_experiment_config(args.config, args.config_overrides)
        apply_experiment_config(args, config)
    if getattr(args, "task_plugin", "image_classification") != "image_classification":
        raise ValueError(
            "main_tune.py is the image-classification entrypoint. Use "
            "run_experiment.py for task selection.")
    if args.mode == "champion_challenger" and not getattr(args, "resolved_config", None):
        raise ValueError(
            "New AutoResearch runs require --config so the protocol is immutable.")
    if getattr(args, "resolved_config", None):
        from engine.config import persist_resolved_config
        persist_resolved_config(args)

    # Auto-detect nb_classes from dataset if not explicitly set
    if args.nb_classes is None:
        from util.datasets_for_tune import get_num_classes
        args.nb_classes = get_num_classes(
            args.dataset_name, args.sampling_protocol)
        print(f"Auto-detected nb_classes={args.nb_classes} for dataset '{args.dataset_name}'")

    # Optuna and research modes return before main_manual(), so seed all modes
    # here rather than relying on the manual-training initialization below.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Ensure generated plugins are loaded before Optuna or research dispatch
    from strategies.components import discover_strategy_plugins
    discover_strategy_plugins()

    if args.mode == 'optuna':
        from trainer.optuna_objective import run_optuna_study
        run_optuna_study(args)
        return

    if args.mode == 'champion_challenger':
        from engine.orchestrator import run_champion_challenger
        run_champion_challenger(args)
        return

    main_manual(args)


def main_manual(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    # print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    # 构建数据集
    dataset_train = build_dataset_for_protocol(is_train=True, args=args)
    dataset_val = build_dataset_for_protocol(is_train=False, args=args)

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank,
                shuffle=True)  # shuffle=True to reduce validation bias
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and args.log_dir and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    mixup_fn = build_batch_mixer(args)
    if mixup_fn is not None:
        print("Mixup is activated!")

    # ------------------- 模型构建与微调配置 -------------------
    # 1. 创建原始模型
    model = build_model(args)

    # 2. 配置微调方式（内部会加载预训练权重、冻结层、插入 adapter 等）
    model = configure_model_for_finetuning(model, args)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # 3. 将模型移到设备
    model.to(device)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    [print(name) for name, p in model.named_parameters() if p.requires_grad]

    # print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    # 4. 分布式包装（注意：必须在模型配置完成之后进行）
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    else:
        model_without_ddp = model

    # 5. 创建优化器（仅优化 trainable_params，不再使用 layer_decay，因为多数高效微调方法不适用）
    #    如果希望全参数微调时使用 layer_decay，可在此处判断 args.finetune_method
    if args.finetune_method == 'full' and args.layer_decay > 0:
        # 使用层衰减（适用于全参数微调）
        param_groups = lrd.param_groups_lrd(
            model_without_ddp, args.weight_decay,
            no_weight_decay_list=model_without_ddp.no_weight_decay(),
            layer_decay=args.layer_decay
        )
        optimizer = build_optimizer(param_groups, args, args.lr)
    else:
        # 常规优化器
        param_groups = lrd.param_groups_lrd(
            model_without_ddp, args.weight_decay,
            no_weight_decay_list=model_without_ddp.no_weight_decay(),
            layer_decay=args.layer_decay
        )
        optimizer = build_optimizer(param_groups, args, args.lr)

    loss_scaler = NativeScaler(enabled=args.amp)

    criterion = build_criterion(
        args, model=model_without_ddp, mixup_active=mixup_fn is not None)

    print("criterion = %s" % str(criterion))

    # 6. 可选：从 checkpoint 恢复训练（注意：这会覆盖微调方法中加载的权重，仅用于断点续训）
    #    如果需要恢复训练，请确保 checkpoint 与当前微调方法兼容。
    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    # 打印可训练参数量
    n_parameters = sum(p.numel() for p in trainable_params)
    print('number of trainable params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.eval:
        test_stats = evaluate(
            data_loader_val, model, device, use_tta=args.tta,
            use_amp=args.amp)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0

    for epoch in range(args.start_epoch, args.epochs):
        if hasattr(data_loader_train.sampler, 'set_epoch'):
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, mixup_fn,
            log_writer=log_writer,
            args=args
        )

        if args.output_dir and epoch == args.epochs - 1:
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)
        test_stats = None
        if epoch == args.epochs - 1:
            test_stats = evaluate(
                data_loader_val, model, device, use_tta=args.tta,
                use_amp=args.amp)
            print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
            max_accuracy = max(max_accuracy, test_stats["acc1"])
            print(f'Max accuracy: {max_accuracy:.2f}%')

        if log_writer is not None and test_stats is not None:
            log_writer.add_scalar('perf/test_acc1', test_stats['acc1'], epoch)
            log_writer.add_scalar('perf/test_acc5', test_stats['acc5'], epoch)
            log_writer.add_scalar('perf/test_loss', test_stats['loss'], epoch)

        log_stats = {
            **{f'train_{key}': value for key, value in train_stats.items()},
            'epoch': epoch,
            'n_parameters': n_parameters,
        }
        if test_stats is not None:
            log_stats.update({
                f'test_{key}': value
                for key, value in test_stats.items()
            })

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
