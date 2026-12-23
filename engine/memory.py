"""Persistent state for champion-challenger fine-tuning research."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from datetime import datetime
from typing import Optional
from engine.metrics import metric_value

from engine.requirements import (
    EARLY_STOP_MIN_MECHANISM_HYPOTHESES,
    FIRST_STRATEGY_ROUND_IDX,
    MIN_UNIQUE_STRATEGIES,
    TARGET_MECHANISM_HYPOTHESES,
    build_hypothesis_progress,
    build_strategy_progress,
)


class ResearchMemory:
    """Store the incumbent champion and the evidence from every challenge.

    A round never overwrites the champion implicitly. The orchestrator records
    the full round first and promotes a candidate explicitly only when it beats
    the incumbent under the configured validation rule.
    """

    SCHEMA_VERSION = 3

    def __init__(self, filepath="research_memory.json"):
        self.filepath = filepath
        self.data = self._load()

    def _empty(self):
        now = datetime.now().isoformat()
        return {
            "schema_version": self.SCHEMA_VERSION,
            "created": now,
            "updated": now,
            "champion": None,
            "rounds": [],
            "requirements": {
                "minimum_unique_strategies": MIN_UNIQUE_STRATEGIES,
                "minimum_unique_strategies_is_legacy_only": True,
                "baseline_counts_toward_minimum": False,
                "target_mechanism_hypotheses":
                    TARGET_MECHANISM_HYPOTHESES,
                "early_stop_minimum_hypotheses":
                    EARLY_STOP_MIN_MECHANISM_HYPOTHESES,
            },
            "strategy_progress": build_strategy_progress([]),
            "hypothesis_progress": build_hypothesis_progress([], []),
        }

    def _load(self):
        if not os.path.exists(self.filepath):
            return self._empty()
        with open(self.filepath, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        version = data.get("schema_version", 1)
        if version > self.SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported research memory schema: "
                f"{version!r}")
        data.setdefault("champion", None)
        data.setdefault("rounds", [])
        data["schema_version"] = self.SCHEMA_VERSION
        data["requirements"] = {
            "minimum_unique_strategies": MIN_UNIQUE_STRATEGIES,
            "minimum_unique_strategies_is_legacy_only": True,
            "baseline_counts_toward_minimum": False,
            "target_mechanism_hypotheses": TARGET_MECHANISM_HYPOTHESES,
            "early_stop_minimum_hypotheses":
                EARLY_STOP_MIN_MECHANISM_HYPOTHESES,
        }
        data["strategy_progress"] = self._progress_from_rounds(
            data["rounds"])
        data["hypothesis_progress"] = self._hypothesis_progress_from_rounds(
            data["rounds"])
        return data

    @staticmethod
    def _progress_from_rounds(rounds):
        fingerprints = []
        for item in rounds:
            if item.get("round_idx", 0) < FIRST_STRATEGY_ROUND_IDX:
                continue
            challenger = item.get("challenger") or {}
            fingerprint = (challenger.get("proposal") or {}).get("fingerprint")
            if fingerprint:
                fingerprints.append(fingerprint)
        return build_strategy_progress(fingerprints)

    def _refresh_strategy_progress(self):
        self.data["strategy_progress"] = self._progress_from_rounds(
            self.data["rounds"])
        return self.data["strategy_progress"]

    @staticmethod
    def _hypothesis_progress_from_rounds(rounds):
        hypothesis_ids = []
        for item in rounds:
            if item.get("round_idx", 0) < FIRST_STRATEGY_ROUND_IDX:
                continue
            proposal = ((item.get("challenger") or {}).get("proposal") or {})
            # Do not reinterpret legacy numeric fingerprints as causal
            # hypotheses during schema migration.
            hypothesis_id = proposal.get("hypothesis_id")
            if hypothesis_id:
                hypothesis_ids.append(hypothesis_id)
        return build_hypothesis_progress(hypothesis_ids, hypothesis_ids)

    def _refresh_hypothesis_progress(self):
        self.data["hypothesis_progress"] = (
            self._hypothesis_progress_from_rounds(self.data["rounds"]))
        return self.data["hypothesis_progress"]

    def _save(self):
        self.data["updated"] = datetime.now().isoformat()
        directory = os.path.dirname(os.path.abspath(self.filepath))
        os.makedirs(directory, exist_ok=True)
        temporary = f"{self.filepath}.tmp"
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(
                self.data, stream, indent=2, ensure_ascii=False, default=str)
        os.replace(temporary, self.filepath)

    def configure_protocol(self, policy=None, protocol_hash=None):
        """Bind newly configured research evidence to the frozen run policy."""
        policy = dict(policy or {})
        existing_hash = self.data.get("protocol_hash")
        if protocol_hash and existing_hash and existing_hash != protocol_hash:
            raise ValueError(
                "Research memory belongs to a different protocol_hash; use a new artifact root")
        requirements = dict(self.data.get("requirements") or {})
        for key in ("target_mechanism_hypotheses", "early_stop_minimum_hypotheses"):
            if key in policy:
                requirements[key] = int(policy[key])
        self.data["requirements"] = requirements
        progress = self._hypothesis_progress_from_rounds(self.data["rounds"])
        self.data["hypothesis_progress"] = build_hypothesis_progress(
            progress["proposed_ids"], progress["evaluated_ids"],
            requirements.get("target_mechanism_hypotheses", TARGET_MECHANISM_HYPOTHESES),
            requirements.get("early_stop_minimum_hypotheses", EARLY_STOP_MIN_MECHANISM_HYPOTHESES))
        if protocol_hash:
            self.data["protocol_hash"] = protocol_hash
        self._save()
        return deepcopy(self.data)

    def get_champion(self) -> Optional[dict]:
        champion = self.data.get("champion")
        return deepcopy(champion) if champion else None

    def promote(self, candidate: dict, round_idx: int, reason: str) -> dict:
        required = {
            "strategy", "method", "params", "checkpoint", "proposal"}
        missing = required.difference(candidate)
        if missing:
            raise ValueError(f"Champion candidate is missing fields: {sorted(missing)}")
        metric_value(candidate)
        champion = {
            **deepcopy(candidate),
            "source_round": round_idx,
            "promotion_reason": reason,
            "promoted_at": datetime.now().isoformat(),
        }
        self.data["champion"] = champion
        self._save()
        return deepcopy(champion)

    def record_round(self, entry: dict) -> dict:
        stored = deepcopy(entry)
        stored.setdefault("round_idx", self.get_next_round_idx())
        stored.setdefault("status", "completed")
        stored.setdefault("timestamp", datetime.now().isoformat())
        self.data["rounds"].append(stored)
        progress = self._refresh_strategy_progress()
        hypothesis_progress = self._refresh_hypothesis_progress()
        stored["strategy_progress"] = deepcopy(progress)
        stored["hypothesis_progress"] = deepcopy(hypothesis_progress)
        self.data["rounds"][-1] = stored
        self._save()
        return deepcopy(stored)

    def record_failure(
            self, round_idx: int, phase: str, challenger: Optional[dict],
            error="") -> dict:
        return self.record_round({
            "round_idx": round_idx,
            "status": "failed",
            "phase": phase,
            "challenger": deepcopy(challenger) if challenger else None,
            "error": str(error),
        })

    def get_all_rounds(self):
        return deepcopy(self.data["rounds"])

    def get_next_round_idx(self):
        if not self.data["rounds"]:
            return 0
        return max(item.get("round_idx", -1) for item in self.data["rounds"]) + 1

    def evaluated_fingerprints(self):
        fingerprints = set()
        champion = self.data.get("champion") or {}
        champion_fp = (champion.get("proposal") or {}).get("fingerprint")
        if champion_fp:
            fingerprints.add(champion_fp)
        for item in self.data["rounds"]:
            challenger = item.get("challenger") or {}
            fingerprint = (challenger.get("proposal") or {}).get("fingerprint")
            if fingerprint:
                fingerprints.add(fingerprint)
        return fingerprints

    def evaluated_strategy_families(self):
        """Return mechanism-family IDs that have consumed an outer EXP.

        A family is intentionally coarser than a manifest fingerprint.  One
        optimizer schedule, LSJ transform family, or loss-reweighting family
        may contain many Optuna values, but it gets one outer strategy
        experiment.  Historical evidence falls back to ``research.family``.
        """
        families = set()
        for item in self.data["rounds"]:
            if item.get("round_idx", 0) < FIRST_STRATEGY_ROUND_IDX:
                continue
            research = (((item.get("challenger") or {}).get("proposal") or {})
                        .get("research") or {})
            family = research.get("strategy_family") or research.get("family")
            if family:
                families.add(str(family))
        return families

    def evaluated_mechanism_keys(self):
        """Return structural component identities already evaluated."""
        keys = set()
        for item in self.data["rounds"]:
            if item.get("round_idx", 0) < FIRST_STRATEGY_ROUND_IDX:
                continue
            proposal = ((item.get("challenger") or {}).get("proposal") or {})
            key = proposal.get("mechanism_key")
            if key:
                keys.add(str(key))
        return keys

    def get_strategy_progress(self):
        return deepcopy(self._refresh_strategy_progress())

    def get_hypothesis_progress(self):
        return deepcopy(self._refresh_hypothesis_progress())
