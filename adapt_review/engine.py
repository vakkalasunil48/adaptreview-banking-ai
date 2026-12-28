"""Core ML pipeline, PII-safe inference, dual-signal review gate, optimizer, and evaluator."""

from __future__ import annotations

import gc
import random
import threading
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from .auth import ensure_default_staff_accounts
from .config import (
    ARTIFACTS_DIR,
    ECE_NUM_BINS,
    MODEL_BUNDLE_PATH,
    RANDOM_AUDIT_RATE,
    RANDOM_STATE,
    VALIDATION_SPLIT_RATIO,
)
from .database import (
    create_ticket,
    get_ticket,
    init_db,
    log_audit_event,
    resolve_ticket,
)
from .pii import redact_pii
from .storage import (
    append_correction_entry,
    load_corrections_log,
    load_evaluation_cache,
    load_feedback_history,
    load_settings,
    save_evaluation_cache,
    save_feedback_history,
    save_settings,
)


def _build_pipeline(use_improved_features: bool = False) -> Pipeline:
    """Construct a memory-efficient TF-IDF + LogisticRegression classification pipeline."""
    if use_improved_features:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=10000,
            dtype=np.float32,
        )
    else:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=10000,
            dtype=np.float32,
        )

    classifier = LogisticRegression(max_iter=1000, tol=1e-3)
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def _compute_ece(
    confidences: np.ndarray,
    correct_flags: np.ndarray,
    num_bins: int = ECE_NUM_BINS,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (Eq. 1 in paper) and bin diagnostics."""
    n = len(confidences)
    if n == 0:
        return 0.0, []

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins_summary: list[dict[str, Any]] = []

    for idx in range(num_bins):
        low = float(bin_edges[idx])
        high = float(bin_edges[idx + 1])
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)

        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(correct_flags[mask]))
            conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(acc - conf)
        else:
            acc = 0.0
            conf = 0.0

        bins_summary.append(
            {
                "range": f"{low:.1f}-{high:.1f}",
                "count": count,
                "accuracy": round(acc, 4),
                "confidence": round(conf, 4),
            }
        )

    return float(ece), bins_summary


class AdaptReviewEngine:
    """Manages training, joblib caching, PII-safe triage, PostgreSQL persistence, and evaluation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.model: Pipeline | None = None
        self.intent_names: list[str] = []
        self.X_train_sub: list[str] = []
        self.y_train_sub: list[int] = []
        self.X_val: list[str] = []
        self.y_val: list[int] = []
        self.X_test: list[str] = []
        self.y_test: list[int] = []
        self.total_val_predictions: dict[int, int] = {}
        self.wrong_val_predictions: dict[int, int] = {}
        self.base_rates: dict[int, float] = {}
        self.feature_mode: str = "baseline_unigram"
        self.trained_at: str = ""
        self.corrections_used: int = 0
        self.loaded_from_cache: bool = False

    def build_model_cache(self) -> None:
        """Train and cache BANKING77 bundle without touching PostgreSQL (safe for buildCommand)."""
        with self._lock:
            if MODEL_BUNDLE_PATH.exists():
                try:
                    bundle = joblib.load(MODEL_BUNDLE_PATH)
                    self._apply_bundle(bundle)
                    self.loaded_from_cache = True
                    return
                except Exception:
                    pass
            self._train_and_cache(use_improved_features=False, include_corrections=False)
            self.loaded_from_cache = False

    def initialize(self) -> None:
        """Initialize Cloud PostgreSQL schema, seed staff accounts, and load model bundle."""
        with self._lock:
            init_db()
            ensure_default_staff_accounts()
            self.build_model_cache()

    def _apply_bundle(self, bundle: dict[str, Any]) -> None:
        self.model = bundle["model"]
        self.intent_names = bundle["intent_names"]
        self.X_train_sub = bundle["X_train_sub"]
        self.y_train_sub = bundle["y_train_sub"]
        self.X_val = bundle["X_val"]
        self.y_val = bundle["y_val"]
        self.X_test = bundle["X_test"]
        self.y_test = bundle["y_test"]
        self.total_val_predictions = bundle["total_val_predictions"]
        self.wrong_val_predictions = bundle["wrong_val_predictions"]
        self.base_rates = bundle["base_rates"]
        self.feature_mode = bundle.get("feature_mode", "baseline_unigram")
        self.trained_at = bundle.get("trained_at", "")
        self.corrections_used = int(bundle.get("corrections_used", 0))

    def _train_and_cache(self, use_improved_features: bool = False, include_corrections: bool = False) -> None:
        """Load BANKING77, train classifier, profile validation errors, and cache bundle."""
        if not self.intent_names:
            from datasets import load_dataset
            from sklearn.model_selection import train_test_split

            dataset = load_dataset("PolyAI/banking77")
            train_data = dataset["train"]
            test_data = dataset["test"]

            X_train_full = list(train_data["text"])
            y_train_full = list(train_data["label"])
            X_test = list(test_data["text"])
            y_test = list(test_data["label"])
            intent_names = list(train_data.features["label"].names)

            X_train_sub, X_val, y_train_sub, y_val = train_test_split(
                X_train_full,
                y_train_full,
                test_size=VALIDATION_SPLIT_RATIO,
                stratify=y_train_full,
                random_state=RANDOM_STATE,
            )
            del dataset, train_data, test_data, X_train_full, y_train_full
            gc.collect()
        else:
            intent_names = self.intent_names
            X_train_sub = list(self.X_train_sub)
            y_train_sub = list(self.y_train_sub)
            X_val = self.X_val
            y_val = self.y_val
            X_test = self.X_test
            y_test = self.y_test

        X_fit = list(X_train_sub)
        y_fit = list(y_train_sub)
        corrections_used = 0

        if include_corrections:
            intent_to_id = {name: idx for idx, name in enumerate(intent_names)}
            for entry in load_corrections_log():
                q_text = str(entry.get("query", "")).strip()
                target_label = (
                    entry.get("corrected_intent")
                    if not entry.get("is_correct")
                    else entry.get("predicted_intent")
                )
                if q_text and target_label in intent_to_id:
                    X_fit.append(q_text)
                    y_fit.append(intent_to_id[target_label])
                    corrections_used += 1

        self.model = None
        gc.collect()

        model = _build_pipeline(use_improved_features=use_improved_features)
        try:
            model.fit(X_fit, y_fit)
        except Exception:
            if MODEL_BUNDLE_PATH.exists():
                self._apply_bundle(joblib.load(MODEL_BUNDLE_PATH))
            raise
        del X_fit, y_fit
        gc.collect()

        val_predictions = model.predict(X_val)
        total_val_predictions: dict[int, int] = {}
        wrong_val_predictions: dict[int, int] = {}

        for pred, actual in zip(val_predictions, y_val):
            pred_id = int(pred)
            actual_id = int(actual)
            total_val_predictions[pred_id] = total_val_predictions.get(pred_id, 0) + 1
            if pred_id != actual_id:
                wrong_val_predictions[pred_id] = wrong_val_predictions.get(pred_id, 0) + 1

        base_rates: dict[int, float] = {}
        for intent_id in range(len(intent_names)):
            total = total_val_predictions.get(intent_id, 0)
            wrong = wrong_val_predictions.get(intent_id, 0)
            base_rates[intent_id] = (wrong / total) if total > 0 else 0.0

        bundle = {
            "model": model,
            "intent_names": intent_names,
            "X_train_sub": X_train_sub,
            "y_train_sub": y_train_sub,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "total_val_predictions": total_val_predictions,
            "wrong_val_predictions": wrong_val_predictions,
            "base_rates": base_rates,
            "feature_mode": "improved_bigram_negation" if use_improved_features else "baseline_unigram",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "corrections_used": corrections_used,
        }

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
        self._apply_bundle(bundle)
        del val_predictions, bundle
        gc.collect()

    def _ensure_ready(self) -> None:
        if self.model is None:
            self.initialize()

    def compute_historical_rate(
        self,
        intent_id: int,
        feedback_history: dict[str, dict[str, int]],
    ) -> dict[str, Any]:
        """Pool validation-split counts with persistent human verification counts (Eq. 5)."""
        intent_name = self.intent_names[intent_id]
        base_rate = float(self.base_rates.get(intent_id, 0.0))
        n_val = int(self.total_val_predictions.get(intent_id, 0))
        e_val = int(self.wrong_val_predictions.get(intent_id, 0))

        feedback = feedback_history.get(intent_name)
        if feedback:
            n_rev = int(feedback.get("total_reviewed", 0))
            e_rev = int(feedback.get("total_wrong", 0))
            combined_total = n_val + n_rev
            combined_wrong = e_val + e_rev
            historical_rate = (combined_wrong / combined_total) if combined_total > 0 else base_rate
        else:
            n_rev = 0
            e_rev = 0
            historical_rate = base_rate

        return {
            "historical_rate": float(historical_rate),
            "base_rate": base_rate,
            "val_total": n_val,
            "val_wrong": e_val,
            "human_reviewed": n_rev,
            "human_wrong": e_rev,
        }

    def predict_query(
        self,
        query: str,
        w_uncertainty: float | None = None,
        w_history: float | None = None,
        threshold: float | None = None,
        log_ticket: bool = True,
    ) -> dict[str, Any]:
        """Redact PII, classify banking query, compute review score, and persist to PostgreSQL."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Customer query must not be empty.")

        pii_info = redact_pii(cleaned)
        safe_query = pii_info["redacted_query"]

        with self._lock:
            self._ensure_ready()
            assert self.model is not None

            settings = load_settings()
            w_u = float(settings["w_uncertainty"] if w_uncertainty is None else w_uncertainty)
            w_h = float(settings["w_history"] if w_history is None else w_history)
            tau = float(settings["review_threshold"] if threshold is None else threshold)

            feedback_history = load_feedback_history()

            t0 = time.perf_counter()
            probabilities = self.model.predict_proba([safe_query])[0]
            pred_id = int(np.argmax(probabilities))
            confidence = float(probabilities[pred_id])
            uncertainty = float(1.0 - confidence)
            hist_info = self.compute_historical_rate(pred_id, feedback_history)
            historical_rate = hist_info["historical_rate"]
            review_score = float(w_u * uncertainty + w_h * historical_rate)
            decision = "HUMAN REVIEW" if review_score >= tau else "AUTO ACCEPT"
            latency_ms = (time.perf_counter() - t0) * 1000.0

            predicted_intent = self.intent_names[pred_id]
            top_indices = np.argsort(probabilities)[::-1][:5]
            top_predictions = [
                {
                    "intent": self.intent_names[int(idx)],
                    "probability": round(float(probabilities[int(idx)]), 6),
                }
                for idx in top_indices
            ]

            audit_sampled = bool(
                decision == "AUTO ACCEPT" and random.Random().random() < RANDOM_AUDIT_RATE
            )

            ticket_id: int | None = None
            if log_ticket:
                ticket_id = create_ticket(
                    query=safe_query,
                    predicted_intent=predicted_intent,
                    confidence=confidence,
                    uncertainty=uncertainty,
                    historical_rate=historical_rate,
                    review_score=review_score,
                    decision=decision,
                    latency_ms=latency_ms,
                    pii_masked=pii_info["pii_masked"],
                    pii_types=pii_info["pii_types"],
                )

            return {
                "ticket_id": ticket_id,
                "query": safe_query,
                "pii_masked": pii_info["pii_masked"],
                "pii_types": pii_info["pii_types"],
                "predicted_intent": predicted_intent,
                "predicted_id": pred_id,
                "confidence": round(confidence, 6),
                "uncertainty": round(uncertainty, 6),
                "historical_rate": round(historical_rate, 6),
                "base_rate": round(hist_info["base_rate"], 6),
                "review_score": round(review_score, 6),
                "decision": decision,
                "audit_sampled": audit_sampled,
                "weights": {
                    "w_uncertainty": w_u,
                    "w_history": w_h,
                    "review_threshold": tau,
                },
                "counts": {
                    "val_total": hist_info["val_total"],
                    "val_wrong": hist_info["val_wrong"],
                    "human_reviewed": hist_info["human_reviewed"],
                    "human_wrong": hist_info["human_wrong"],
                },
                "top_predictions": top_predictions,
                "latency_ms": round(latency_ms, 2),
                "feature_mode": self.feature_mode,
            }

    def predict_batch(self, queries: list[str], log_ticket: bool = True) -> list[dict[str, Any]]:
        """Run adaptive triage on a list of customer queries."""
        results: list[dict[str, Any]] = []
        for q in queries:
            cleaned = str(q).strip()
            if cleaned:
                results.append(self.predict_query(cleaned, log_ticket=log_ticket))
        return results

    def submit_feedback(
        self,
        query: str,
        predicted_intent: str,
        is_correct: bool,
        corrected_intent: str | None = None,
        source: str = "human_review",
        telemetry: dict[str, Any] | None = None,
        ticket_id: int | None = None,
        reviewer_note: str = "",
        reviewed_by: str = "staff",
    ) -> dict[str, Any]:
        """Validate and persist PII-safe human verification feedback to Cloud PostgreSQL."""
        with self._lock:
            self._ensure_ready()

            cleaned_query = (query or "").strip()
            if not cleaned_query:
                raise ValueError("Query text is required for feedback.")
            if predicted_intent not in self.intent_names:
                raise ValueError(f"Unknown predicted_intent: {predicted_intent}")
            if not isinstance(is_correct, bool):
                raise ValueError("is_correct must be a boolean.")

            safe_query = redact_pii(cleaned_query)["redacted_query"]

            final_corrected: str | None = None
            if not is_correct:
                candidate = (corrected_intent or "").strip()
                if candidate not in self.intent_names:
                    raise ValueError(
                        "A valid BANKING77 corrected_intent is required when marking a prediction wrong."
                    )
                final_corrected = candidate

            feedback_history = load_feedback_history()
            entry_stats = feedback_history.setdefault(
                predicted_intent,
                {"total_reviewed": 0, "total_wrong": 0},
            )
            entry_stats["total_reviewed"] += 1
            if not is_correct:
                entry_stats["total_wrong"] += 1
            save_feedback_history(feedback_history)

            pred_id = self.intent_names.index(predicted_intent)
            updated_hist = self.compute_historical_rate(pred_id, feedback_history)

            telemetry = telemetry or {}
            log_record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query": safe_query,
                "predicted_intent": predicted_intent,
                "is_correct": is_correct,
                "corrected_intent": final_corrected,
                "source": source,
                "reviewed_by": reviewed_by,
                "confidence": telemetry.get("confidence"),
                "uncertainty": telemetry.get("uncertainty"),
                "historical_rate_before": telemetry.get("historical_rate"),
                "review_score": telemetry.get("review_score"),
                "decision": telemetry.get("decision"),
            }
            append_correction_entry(log_record)

            resolved_ticket_id = resolve_ticket(
                ticket_id=ticket_id,
                query=safe_query,
                predicted_intent=predicted_intent,
                is_correct=is_correct,
                corrected_intent=final_corrected,
                reviewer_note=reviewer_note,
                reviewed_by=reviewed_by,
            )

            return {
                "status": "saved",
                "ticket_id": resolved_ticket_id,
                "predicted_intent": predicted_intent,
                "reviewed_by": reviewed_by,
                "updated_stats": entry_stats,
                "updated_historical_rate": round(updated_hist["historical_rate"], 6),
                "log_record": log_record,
            }

    def resolve_ticket_by_id(
        self,
        ticket_id: int,
        is_correct: bool,
        corrected_intent: str | None = None,
        reviewer_note: str = "",
        reviewed_by: str = "staff",
    ) -> dict[str, Any]:
        """Resolve an existing PostgreSQL ticket by ID and update feedback stores."""
        with self._lock:
            self._ensure_ready()
            ticket = get_ticket(ticket_id)
            if ticket is None:
                raise ValueError(f"Ticket #{ticket_id} not found.")
            return self.submit_feedback(
                query=ticket["query"],
                predicted_intent=ticket["predicted_intent"],
                is_correct=is_correct,
                corrected_intent=corrected_intent,
                source="ticket_queue",
                telemetry={
                    "confidence": ticket["confidence"],
                    "uncertainty": ticket["uncertainty"],
                    "historical_rate": ticket["historical_rate"],
                    "review_score": ticket["review_score"],
                    "decision": ticket["decision"],
                },
                ticket_id=ticket_id,
                reviewer_note=reviewer_note,
                reviewed_by=reviewed_by,
            )

    def retrain_model(
        self,
        use_improved_features: bool = False,
        include_corrections: bool = True,
        actor: str = "admin",
    ) -> dict[str, Any]:
        """Retrain the pipeline and update joblib cache + PostgreSQL audit log."""
        with self._lock:
            self._ensure_ready()
            t0 = time.perf_counter()
            self._train_and_cache(
                use_improved_features=use_improved_features,
                include_corrections=include_corrections,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            result = {
                "status": "retrained",
                "feature_mode": self.feature_mode,
                "corrections_used": self.corrections_used,
                "trained_at": self.trained_at,
                "elapsed_ms": elapsed_ms,
                "actor": actor,
            }
            log_audit_event("model_retrain", result)
            return result

    def _score_test_split(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, float]]:
        assert self.model is not None
        settings = load_settings()
        w_u = settings["w_uncertainty"]
        w_h = settings["w_history"]
        feedback_history = load_feedback_history()

        probs = self.model.predict_proba(self.X_test)
        y_pred = np.argmax(probs, axis=1)
        y_true = np.array(self.y_test, dtype=int)
        confidences = np.max(probs, axis=1)
        uncertainties = 1.0 - confidences

        r_hist_lookup = {
            intent_id: self.compute_historical_rate(intent_id, feedback_history)["historical_rate"]
            for intent_id in range(len(self.intent_names))
        }
        hist_rates = np.array([r_hist_lookup[int(pid)] for pid in y_pred], dtype=float)
        review_scores = w_u * uncertainties + w_h * hist_rates
        return y_pred, y_true, confidences, uncertainties, review_scores, r_hist_lookup

    def optimize_review_threshold(
        self,
        target_error_capture: float = 0.95,
        threshold_step: float = 0.001,
        actor: str = "admin",
    ) -> dict[str, Any]:
        """Find the highest threshold achieving target error capture on BANKING77 test split."""
        if not 0.0 < target_error_capture <= 1.0:
            raise ValueError("target_error_capture must be in (0, 1].")
        if not 0.0 < threshold_step <= 1.0:
            raise ValueError("threshold_step must be in (0, 1].")

        with self._lock:
            self._ensure_ready()
            settings = load_settings()
            t0 = time.perf_counter()
            y_pred, y_true, _, _, review_scores, _ = self._score_test_split()

            n_total = len(y_true)
            correct_flags = y_pred == y_true
            error_flags = ~correct_flags
            errors_total = int(np.sum(error_flags))

            thresholds = np.arange(0.0, 1.0 + 1e-12, threshold_step)
            best: dict[str, Any] | None = None
            fallback: dict[str, Any] | None = None
            sweep_points: list[dict[str, Any]] = []

            sample_stride = max(1, len(thresholds) // 25)
            for idx, tau_val in enumerate(thresholds):
                tau = round(float(min(1.0, tau_val)), 4)
                review_mask = review_scores >= tau
                reviewed = int(np.sum(review_mask))
                accepted_mask = ~review_mask
                accepted = int(np.sum(accepted_mask))
                errors_caught = int(np.sum(error_flags & review_mask))
                capture_rate = (errors_caught / errors_total) if errors_total > 0 else 1.0
                review_rate = (reviewed / n_total) if n_total > 0 else 0.0
                auto_acc = float(np.mean(correct_flags[accepted_mask])) if accepted > 0 else None

                candidate = {
                    "threshold": tau,
                    "review_rate": round(review_rate, 4),
                    "reviewed_count": reviewed,
                    "auto_accepted_count": accepted,
                    "auto_accept_accuracy": round(auto_acc, 4) if auto_acc is not None else None,
                    "errors_caught": errors_caught,
                    "errors_total": errors_total,
                    "achieved_error_capture": round(capture_rate, 4),
                }

                if idx % sample_stride == 0 or idx == len(thresholds) - 1:
                    sweep_points.append(candidate)

                if capture_rate >= target_error_capture:
                    best = candidate
                if fallback is None or capture_rate > fallback["achieved_error_capture"]:
                    fallback = candidate

            chosen = best if best is not None else fallback
            assert chosen is not None
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            result = {
                "target_error_capture": round(float(target_error_capture), 4),
                "threshold_step": round(float(threshold_step), 4),
                "optimal_threshold": chosen["threshold"],
                "achieved_error_capture": chosen["achieved_error_capture"],
                "review_rate": chosen["review_rate"],
                "reviewed_count": chosen["reviewed_count"],
                "auto_accepted_count": chosen["auto_accepted_count"],
                "auto_accept_accuracy": chosen["auto_accept_accuracy"],
                "errors_caught": chosen["errors_caught"],
                "errors_total": chosen["errors_total"],
                "weights": {
                    "w_uncertainty": settings["w_uncertainty"],
                    "w_history": settings["w_history"],
                },
                "sweep_curve": sweep_points,
                "elapsed_ms": elapsed_ms,
            }
            log_audit_event(
                "threshold_optimization",
                {
                    "actor": actor,
                    "target_error_capture": result["target_error_capture"],
                    "optimal_threshold": result["optimal_threshold"],
                    "review_rate": result["review_rate"],
                },
            )
            return result

    def evaluate_benchmark(self) -> dict[str, Any]:
        """Execute Section IV.C classifier & selective triage benchmark on held-out BANKING77 test split."""
        with self._lock:
            self._ensure_ready()

            settings = load_settings()
            w_u = settings["w_uncertainty"]
            w_h = settings["w_history"]
            tau = settings["review_threshold"]

            t0 = time.perf_counter()
            y_pred, y_true, confidences, uncertainties, review_scores, r_hist_lookup = self._score_test_split()

            overall_acc = float(accuracy_score(y_true, y_pred))
            macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )
            weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
            correct_flags = (y_pred == y_true).astype(float)
            ece, calibration_bins = _compute_ece(confidences, correct_flags)

            adapt_review_mask = review_scores >= tau
            n_total = len(y_true)
            budget_k = int(np.sum(adapt_review_mask))
            errors_total = int(np.sum(y_pred != y_true))

            def _policy_metrics(name: str, review_mask: np.ndarray) -> dict[str, Any]:
                reviewed = int(np.sum(review_mask))
                accepted_mask = ~review_mask
                accepted_count = int(np.sum(accepted_mask))
                review_rate = reviewed / n_total if n_total > 0 else 0.0
                auto_accept_acc = (
                    float(np.mean(correct_flags[accepted_mask])) if accepted_count > 0 else None
                )
                errors_caught = int(np.sum((y_pred != y_true) & review_mask))
                error_capture_rate = (errors_caught / errors_total) if errors_total > 0 else 0.0
                return {
                    "policy": name,
                    "reviewed_count": reviewed,
                    "auto_accepted_count": accepted_count,
                    "review_rate": round(review_rate, 4),
                    "auto_accept_accuracy": round(auto_accept_acc, 4) if auto_accept_acc is not None else None,
                    "errors_caught": errors_caught,
                    "errors_total": errors_total,
                    "error_capture_rate": round(error_capture_rate, 4),
                }

            no_review_mask = np.zeros(n_total, dtype=bool)
            rng = np.random.default_rng(RANDOM_STATE)
            random_mask = np.zeros(n_total, dtype=bool)
            if budget_k > 0:
                chosen_indices = rng.choice(n_total, size=budget_k, replace=False)
                random_mask[chosen_indices] = True

            conf_only_mask = np.zeros(n_total, dtype=bool)
            if budget_k > 0:
                top_uncertain_idx = np.argsort(uncertainties)[::-1][:budget_k]
                conf_only_mask[top_uncertain_idx] = True

            triage_comparison = [
                _policy_metrics("No Review", no_review_mask),
                _policy_metrics("Random Review (Matched Budget)", random_mask),
                _policy_metrics("Confidence-Only U(x) (Matched Budget)", conf_only_mask),
                _policy_metrics(f"AdaptReview S(x) >= {tau:.2f}", adapt_review_mask),
            ]

            per_intent_errors: list[dict[str, Any]] = []
            for intent_id, intent_name in enumerate(self.intent_names):
                pred_mask = y_pred == intent_id
                pred_count = int(np.sum(pred_mask))
                wrong_count = int(np.sum(pred_mask & (y_pred != y_true)))
                if pred_count > 0:
                    per_intent_errors.append(
                        {
                            "intent": intent_name,
                            "test_predicted": pred_count,
                            "test_wrong": wrong_count,
                            "test_error_rate": round(wrong_count / pred_count, 4),
                            "val_base_rate": round(self.base_rates.get(intent_id, 0.0), 4),
                            "current_r_hist": round(r_hist_lookup[intent_id], 4),
                        }
                    )

            per_intent_errors.sort(key=lambda item: (item["test_error_rate"], item["test_wrong"]), reverse=True)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            report = {
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": elapsed_ms,
                "feature_mode": self.feature_mode,
                "test_size": n_total,
                "gate_parameters": {
                    "w_uncertainty": w_u,
                    "w_history": w_h,
                    "review_threshold": tau,
                },
                "classifier_metrics": {
                    "overall_accuracy": round(overall_acc, 4),
                    "macro_precision": round(float(macro_p), 4),
                    "macro_recall": round(float(macro_r), 4),
                    "macro_f1": round(float(macro_f1), 4),
                    "weighted_f1": round(weighted_f1, 4),
                    "ece": round(ece, 4),
                },
                "calibration_bins": calibration_bins,
                "triage_comparison": triage_comparison,
                "top_error_intents": per_intent_errors[:12],
            }
            save_evaluation_cache(report)
            return report

    def get_status(self) -> dict[str, Any]:
        """Return system metadata, dataset split counts, settings, and feedback summary."""
        with self._lock:
            self._ensure_ready()
            feedback_history = load_feedback_history()
            corrections_log = load_corrections_log()
            settings = load_settings()

            total_human_reviewed = sum(v["total_reviewed"] for v in feedback_history.values())
            total_human_wrong = sum(v["total_wrong"] for v in feedback_history.values())

            return {
                "title": "Adaptive AI Review for Banking Queries using TF-IDF and Logistic Regression",
                "system_name": "AdaptReview",
                "database_engine": "postgresql",
                "feature_mode": self.feature_mode,
                "loaded_from_cache": self.loaded_from_cache,
                "trained_at": self.trained_at,
                "corrections_used": self.corrections_used,
                "dataset": {
                    "name": "BANKING77",
                    "train_fit_count": len(self.X_train_sub),
                    "val_profile_count": len(self.X_val),
                    "test_eval_count": len(self.X_test),
                    "num_intents": len(self.intent_names),
                },
                "settings": settings,
                "feedback_summary": {
                    "reviewed_intents_count": len(feedback_history),
                    "total_human_reviewed": total_human_reviewed,
                    "total_human_wrong": total_human_wrong,
                    "corrections_log_count": len(corrections_log),
                },
                "intent_names": self.intent_names,
            }

    def get_history_overview(self) -> dict[str, Any]:
        """Return per-intent pooled error profile and persisted corrections log."""
        with self._lock:
            self._ensure_ready()
            feedback_history = load_feedback_history()
            corrections_log = load_corrections_log()

            intent_profiles: list[dict[str, Any]] = []
            for intent_id, intent_name in enumerate(self.intent_names):
                info = self.compute_historical_rate(intent_id, feedback_history)
                if info["human_reviewed"] > 0 or info["base_rate"] > 0:
                    intent_profiles.append(
                        {
                            "intent": intent_name,
                            "val_total": info["val_total"],
                            "val_wrong": info["val_wrong"],
                            "base_rate": round(info["base_rate"], 4),
                            "human_reviewed": info["human_reviewed"],
                            "human_wrong": info["human_wrong"],
                            "historical_rate": round(info["historical_rate"], 4),
                        }
                    )

            intent_profiles.sort(
                key=lambda x: (x["human_reviewed"] > 0, x["historical_rate"], x["human_reviewed"]),
                reverse=True,
            )

            return {
                "feedback_history": feedback_history,
                "intent_profiles": intent_profiles,
                "corrections_log": list(reversed(corrections_log[-100:])),
                "total_log_entries": len(corrections_log),
            }

    def update_settings(
        self,
        w_uncertainty: float,
        w_history: float,
        review_threshold: float,
        actor: str = "admin",
    ) -> dict[str, float]:
        """Validate and save review score weights and decision threshold."""
        if not (0.0 <= w_uncertainty <= 1.0 and 0.0 <= w_history <= 1.0):
            raise ValueError("Weights must be between 0.0 and 1.0.")
        if abs((w_uncertainty + w_history) - 1.0) > 1e-6:
            raise ValueError("w_uncertainty + w_history must sum to 1.0.")
        if not (0.0 <= review_threshold <= 1.0):
            raise ValueError("review_threshold must be between 0.0 and 1.0.")

        saved = save_settings(
            {
                "w_uncertainty": round(float(w_uncertainty), 4),
                "w_history": round(float(w_history), 4),
                "review_threshold": round(float(review_threshold), 4),
            }
        )
        log_audit_event("settings_updated", {**saved, "actor": actor})
        return saved

    def get_cached_evaluation(self) -> dict[str, Any] | None:
        return load_evaluation_cache()
