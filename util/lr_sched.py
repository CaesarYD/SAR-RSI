# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

def adjust_learning_rate(optimizer, epoch, args):
    """Dispatch LR updates to the selected optimization component."""
    from strategies.components import get_optimization_strategy
    component = get_optimization_strategy(args)
    component.validate_args(args)
    return component.adjust_learning_rate(optimizer, epoch, args)
