"""Diversity metrics for champion-challenger admission and analysis.

Computes output-distribution, prediction, representation, complementarity, and
knowledge-transfer metrics between two models before collaborative training.
Pure computation — no training dependencies.
"""

import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict


def compute_kl_divergence(logits_a, logits_b, temperature=1.0):
    """Symmetric KL divergence between two models' output distributions.

    Args:
        logits_a: (N, C) tensor — model A raw logits
        logits_b: (N, C) tensor — model B raw logits
        temperature: softmax temperature

    Returns:
        float: mean symmetric KL divergence over samples
    """
    # Admission thresholds must not depend on CUDA autocast precision.
    logits_a = logits_a.detach().float()
    logits_b = logits_b.detach().float()
    p = F.softmax(logits_a / temperature, dim=-1)
    q = F.softmax(logits_b / temperature, dim=-1)
    eps = torch.finfo(p.dtype).eps
    log_p = p.clamp_min(eps).log()
    log_q = q.clamp_min(eps).log()
    kl_pq = (p * (log_p - log_q)).sum(dim=-1)
    kl_qp = (q * (log_q - log_p)).sum(dim=-1)
    return (0.5 * (kl_pq + kl_qp)).mean().item()


def compute_js_divergence(logits_a, logits_b, temperature=3.0):
    """Mean Jensen-Shannon divergence between temperature-scaled outputs.

    Natural logarithms are used, so the result is bounded by ``log(2)``.
    """
    logits_a = logits_a.detach().float()
    logits_b = logits_b.detach().float()
    p = F.softmax(logits_a / temperature, dim=-1)
    q = F.softmax(logits_b / temperature, dim=-1)
    mixture = 0.5 * (p + q)
    eps = torch.finfo(p.dtype).eps
    log_p = p.clamp_min(eps).log()
    log_q = q.clamp_min(eps).log()
    log_m = mixture.clamp_min(eps).log()
    kl_pm = (p * (log_p - log_m)).sum(dim=-1)
    kl_qm = (q * (log_q - log_m)).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm)).mean().item()


def compute_linear_cka(features_a, features_b):
    """Linear centered-kernel alignment for two aligned feature matrices.

    Feature dimensions may differ; only the sample dimension must match. A
    degenerate representation has no meaningful CKA value and returns ``None``.
    """
    if features_a.ndim < 2 or features_b.ndim < 2:
        raise ValueError("CKA inputs must include sample and feature dimensions")
    if features_a.shape[0] != features_b.shape[0]:
        raise ValueError("CKA inputs must contain the same number of samples")
    if features_a.shape[0] < 2:
        return None

    x = features_a.detach().float().flatten(1)
    y = features_b.detach().float().flatten(1)
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cross = x.transpose(0, 1).matmul(y)
    self_x = x.transpose(0, 1).matmul(x)
    self_y = y.transpose(0, 1).matmul(y)
    numerator = cross.square().sum()
    denominator = torch.sqrt(
        self_x.square().sum() * self_y.square().sum())
    if not torch.isfinite(denominator) or denominator.item() <= 1e-12:
        return None
    return float((numerator / denominator).clamp(0.0, 1.0).item())


def compute_disagreement_matrix(preds_a, preds_b, targets):
    """Compute correctness-difference confusion matrix.

    Returns counts for:
        both_correct, a_correct_b_wrong, a_wrong_b_correct, both_wrong
    """
    correct_a = (preds_a == targets)
    correct_b = (preds_b == targets)

    both_correct = (correct_a & correct_b).sum().item()
    a_correct_b_wrong = (correct_a & ~correct_b).sum().item()
    a_wrong_b_correct = (~correct_a & correct_b).sum().item()
    both_wrong = (~correct_a & ~correct_b).sum().item()

    total = len(targets)
    prediction_disagreement = (preds_a != preds_b).sum().item()
    return {
        'both_correct': both_correct,
        'a_correct_b_wrong': a_correct_b_wrong,
        'a_wrong_b_correct': a_wrong_b_correct,
        'both_wrong': both_wrong,
        'disagreement_rate': (a_correct_b_wrong + a_wrong_b_correct) / total,
        # Keep disagreement_rate as the historical correctness-XOR metric.
        'correctness_disagreement_rate': (
            a_correct_b_wrong + a_wrong_b_correct) / total,
        'prediction_disagreement_count': prediction_disagreement,
        'prediction_disagreement_rate': prediction_disagreement / total,
        'total': total,
    }


def compute_complementarity_gain(acc_a, acc_b, ensemble_acc):
    """How much the ensemble improves over the best single model.

    Returns:
        float: percentage points of improvement
    """
    return ensemble_acc - max(acc_a, acc_b)


def compute_knowledge_transfer_matrix(correct_a, correct_b, targets, num_classes):
    """Per-class matrix: how many samples each model 'taught' the other.

    For each class c:
        kt_a_to_b[c] = count of class-c samples where A was correct but B was wrong
        kt_b_to_a[c] = count of class-c samples where B was correct but A was wrong

    These are the samples where one model could potentially teach the other.

    Returns:
        dict with kt_a_to_b (list), kt_b_to_a (list), class_totals (list)
    """
    kt_a_to_b = [0] * num_classes
    kt_b_to_a = [0] * num_classes
    class_totals = [0] * num_classes

    targets_np = targets.cpu().numpy()
    correct_a_np = correct_a.cpu().numpy()
    correct_b_np = correct_b.cpu().numpy()

    for c in range(num_classes):
        mask = (targets_np == c)
        class_totals[c] = int(mask.sum())
        kt_a_to_b[c] = int((mask & correct_a_np & ~correct_b_np).sum())
        kt_b_to_a[c] = int((mask & correct_b_np & ~correct_a_np).sum())

    return {
        'kt_a_to_b': kt_a_to_b,
        'kt_b_to_a': kt_b_to_a,
        'class_totals': class_totals,
    }


def compute_diversity_report(
        model_a, model_b, data_loader, device, num_classes,
        output_temperature=3.0, use_amp=False):
    """Run a full validation pass and compute all diversity metrics.

    Returns:
        dict with all metrics plus per-sample data for further analysis.
    """
    model_a.eval()
    model_b.eval()

    all_logits_a = []
    all_logits_b = []
    all_preds_a = []
    all_preds_b = []
    all_targets = []
    all_correct_a = []
    all_correct_b = []
    all_features_a = []
    all_features_b = []

    criterion = torch.nn.CrossEntropyLoss()

    total_loss_a = 0.0
    total_loss_b = 0.0
    total_samples = 0

    def _feature_module(model):
        unwrapped = getattr(model, "module", model)
        # ViT uses head. The fallbacks keep the metric available for common
        # CNN/custom classifiers without treating raw inputs as learned
        # representations.
        for name in ("head", "classifier", "fc"):
            module = getattr(unwrapped, name, None)
            if isinstance(module, torch.nn.Module):
                return name, module
        return None, None

    def _capture(destination):
        def hook(_module, inputs):
            if inputs and torch.is_tensor(inputs[0]):
                destination.append(inputs[0].detach().float().flatten(1).cpu())
        return hook

    handles = []
    feature_layer_a, head_a = _feature_module(model_a)
    feature_layer_b, head_b = _feature_module(model_b)
    if head_a is not None and head_b is not None:
        handles = [
            head_a.register_forward_pre_hook(_capture(all_features_a)),
            head_b.register_forward_pre_hook(_capture(all_features_b)),
        ]

    try:
        with torch.no_grad():
            for batch in data_loader:
                images = batch[0]
                target = batch[-1]
                images = images.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                with torch.amp.autocast(
                        'cuda', enabled=(
                            bool(use_amp)
                            and torch.device(device).type == 'cuda')):
                    logits_a = model_a(images)
                    logits_b = model_b(images)
                    loss_a = criterion(logits_a, target)
                    loss_b = criterion(logits_b, target)

                batch_size = images.shape[0]
                total_loss_a += loss_a.item() * batch_size
                total_loss_b += loss_b.item() * batch_size
                total_samples += batch_size

                preds_a = logits_a.argmax(dim=-1)
                preds_b = logits_b.argmax(dim=-1)

                all_logits_a.append(logits_a.cpu())
                all_logits_b.append(logits_b.cpu())
                all_preds_a.append(preds_a.cpu())
                all_preds_b.append(preds_b.cpu())
                all_targets.append(target.cpu())
                all_correct_a.append((preds_a == target).cpu())
                all_correct_b.append((preds_b == target).cpu())
    finally:
        for handle in handles:
            handle.remove()

    logits_a = torch.cat(all_logits_a, dim=0)
    logits_b = torch.cat(all_logits_b, dim=0)
    preds_a = torch.cat(all_preds_a, dim=0)
    preds_b = torch.cat(all_preds_b, dim=0)
    targets = torch.cat(all_targets, dim=0)
    correct_a = torch.cat(all_correct_a, dim=0)
    correct_b = torch.cat(all_correct_b, dim=0)

    acc_a = correct_a.float().mean().item() * 100
    acc_b = correct_b.float().mean().item() * 100
    oracle_accuracy = (correct_a | correct_b).float().mean().item() * 100
    oracle_gain = oracle_accuracy - max(acc_a, acc_b)

    # Ensemble: average softmax probabilities
    ensemble_probs = (F.softmax(logits_a, dim=-1) + F.softmax(logits_b, dim=-1)) / 2.0
    ensemble_preds = ensemble_probs.argmax(dim=-1)
    ensemble_acc = (ensemble_preds == targets).float().mean().item() * 100

    kl_div = compute_kl_divergence(logits_a, logits_b)
    js_div = compute_js_divergence(
        logits_a, logits_b, temperature=output_temperature)
    feature_cka = None
    if (len(all_features_a) == len(all_logits_a)
            and len(all_features_b) == len(all_logits_b)):
        feature_cka = compute_linear_cka(
            torch.cat(all_features_a, dim=0),
            torch.cat(all_features_b, dim=0))
    feature_distance = None if feature_cka is None else 1.0 - feature_cka
    disagreement = compute_disagreement_matrix(preds_a, preds_b, targets)
    comp_gain = compute_complementarity_gain(acc_a, acc_b, ensemble_acc)
    kt_matrix = compute_knowledge_transfer_matrix(correct_a, correct_b, targets, num_classes)

    # Per-class accuracy
    per_class_acc_a = []
    per_class_acc_b = []
    targets_np = targets.numpy()
    correct_a_np = correct_a.numpy()
    correct_b_np = correct_b.numpy()
    for c in range(num_classes):
        mask = targets_np == c
        if mask.sum() > 0:
            per_class_acc_a.append(float(correct_a_np[mask].mean() * 100))
            per_class_acc_b.append(float(correct_b_np[mask].mean() * 100))
        else:
            per_class_acc_a.append(0.0)
            per_class_acc_b.append(0.0)

    return {
        'acc_a': acc_a,
        'acc_b': acc_b,
        'ensemble_acc': ensemble_acc,
        'loss_a': total_loss_a / total_samples,
        'loss_b': total_loss_b / total_samples,
        'kl_divergence': kl_div,
        'js_divergence': js_div,
        'js_temperature': float(output_temperature),
        'feature_cka': feature_cka,
        'feature_distance': feature_distance,
        'feature_layer_a': feature_layer_a,
        'feature_layer_b': feature_layer_b,
        'metric_protocol': {
            'version': 'representation_v2',
            'kl_temperature': 1.0,
            'js_temperature': float(output_temperature),
            'divergence_dtype': 'float32',
            'feature_metric': 'linear_cka_pre_classifier',
        },
        'disagreement': disagreement,
        'complementarity_gain': comp_gain,
        'oracle_accuracy': oracle_accuracy,
        'oracle_gain': oracle_gain,
        'kt_matrix': kt_matrix,
        'per_class_acc_a': per_class_acc_a,
        'per_class_acc_b': per_class_acc_b,
        'num_samples': total_samples,
    }
