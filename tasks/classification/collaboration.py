"""Classification-specific transfer evaluation, kept out of the outer executor."""
from tasks.distillation import ClassificationDistillationAdapter


def evaluate_pair(args, champion, challenger, validation_loader, device,
                  thresholds, history):
    from trainer.distillation_trainer import ChampionChallengerTrainer
    from trainer.diversity_metrics import compute_diversity_report
    from engine.orchestrator import assess_collaboration, build_representation_reference
    # Existing classification protocols use one frozen dataset label order.
    labels = list(range(args.nb_classes))
    adapter = ClassificationDistillationAdapter()
    compatibility = adapter.check_pair(
        {"labels": champion.get("output_signature", {}).get("labels", labels)},
        {"labels": challenger.get("output_signature", {}).get("labels", labels)})
    if not compatibility.supported:
        raise ValueError(f"Incompatible classification pair: {compatibility.reasons}")
    trainer = ChampionChallengerTrainer(
        args, champion, challenger,
        distill_weight=getattr(args, "collab_distill_weight", 0.15),
        distill_temperature=getattr(args, "collab_temperature", 3.0), device=device)
    independent = trainer.evaluate(validation_loader)
    diversity = compute_diversity_report(
        trainer.model_champion, trainer.model_challenger, validation_loader,
        device, args.nb_classes,
        output_temperature=getattr(args, "collab_temperature", 3.0),
        use_amp=getattr(args, "amp", False))
    admission = assess_collaboration(
        independent["champion_acc"], independent["challenger_acc"], diversity,
        thresholds, build_representation_reference(history),
        gate_enabled=getattr(args, "enable_collaboration_gate", True),
        mode=getattr(args, "collaboration_mode", "auto"),
        strategy_recommendation=challenger.get("proposal", {}).get(
            "research", {}).get("collaboration_recommendation"))
    admission.update(compatibility=compatibility.as_dict(), adapter=adapter.identity())
    return trainer, independent, diversity, admission
