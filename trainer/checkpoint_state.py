"""Capture updated model state for checkpoints backed by fixed pretrained weights."""


def trainable_state_with_buffers(model):
    # Frozen parameters are reconstructed from the original pretrained model.
    # Buffers can change during training even when parameters are frozen (BN).
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    names.update(name for name, _ in model.named_buffers())
    return {name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items() if name in names}
