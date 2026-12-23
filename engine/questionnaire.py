"""Machine-readable grounding questionnaire for UI or agent frontends."""

GROUNDING_QUESTIONS = [
    {"id": "dataset.id", "question": "Which registered dataset should be used?", "required": True},
    {"id": "dataset.train_fraction", "question": "What fraction of training data may be used?", "required": True},
    {"id": "dataset.validation", "question": "How should validation be separated from final test data?", "required": True},
    {"id": "baseline_file", "question": "Which user-owned BaselineSpec file defines EXP-000?", "required": True},
    {"id": "stopping.min_completed_challenger_rounds", "question": "How many valid challenger rounds are required at minimum?", "required": True},
    {"id": "stopping.target_gain_over_baseline", "question": "What directed metric gain over baseline defines success?", "required": True},
    {"id": "stopping.max_completed_challenger_rounds", "question": "What is the hard maximum challenger count?", "required": True},
    {"id": "collaboration.mode", "question": "Should collaboration be always, never, or auto?", "choices": ["always", "never", "auto"], "required": True},
    {"id": "collaboration.search_trials", "question": "How many collaboration search trials are allowed?", "required": True},
    {"id": "collaboration.training_epochs", "question": "How many epochs may each collaboration trial train?", "required": True},
    {"id": "collaboration.max_collaboration_rounds", "question": "How many outer experiments may enter collaboration at most?", "required": True},
    {"id": "compute.total_gpus", "question": "How many GPUs may the complete run occupy?", "required": True},
    {"id": "compute.gpus_per_trial", "question": "How many GPUs should one trial use?", "required": True},
    {"id": "compute.max_parallel_trials", "question": "How many trials may run concurrently?", "required": True},
    {"id": "compute.max_gpu_hours", "question": "What is the hard GPU-hour budget?", "required": True},
    {"id": "compute.job_timeout_minutes", "question": "How long may one baseline/search job run?", "required": True},
]
