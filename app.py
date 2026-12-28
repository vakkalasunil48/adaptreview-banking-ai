"""Flask web application and Cloud PostgreSQL Bank Pilot REST API for AdaptReview."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

from typing import Any

from flask import Flask, Response, jsonify, render_template, request, session

from adapt_review.auth import (
    authenticate_user,
    current_user,
    get_or_create_secret_key,
    require_roles,
)
from adapt_review.config import (
    DEFAULT_REVIEW_THRESHOLD,
    DEFAULT_W_HISTORY,
    DEFAULT_W_UNCERTAINTY,
)
from adapt_review.database import (
    export_tickets_csv,
    init_db,
    list_audit_events,
    list_tickets,
    log_audit_event,
)
from adapt_review.engine import AdaptReviewEngine
from adapt_review.storage import reset_feedback_stores

app = Flask(__name__)
app.secret_key = get_or_create_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

engine = AdaptReviewEngine()


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"yes", "true", "1"}:
            return True
        if normalized in {"no", "false", "0"}:
            return False
    raise ValueError("is_correct must be a boolean or 'yes'/'no'.")


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    try:
        engine.initialize()
        ticket_summary = list_tickets(limit=1)["summary"]
        return jsonify(
            {
                "status": "ok",
                "database": "postgresql",
                "model_ready": engine.model is not None,
                "db_ready": True,
                "pii_redaction_enabled": True,
                "rbac_enabled": True,
                "feature_mode": engine.feature_mode,
                "num_intents": len(engine.intent_names),
                "ticket_summary": ticket_summary,
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500


@app.route("/api/auth/me", methods=["GET"])
def api_auth_me():
    user = current_user()
    return jsonify({"authenticated": user is not None, "user": user})


@app.route("/api/auth/login", methods=["POST"])
def api_auth_login():
    engine.initialize()
    payload = request.get_json(silent=True) or {}
    username = str(payload.get("username", ""))
    password = str(payload.get("password", ""))
    user = authenticate_user(username, password)
    if user is None:
        log_audit_event("login_failed", {"username": username.strip().lower()})
        return jsonify({"error": "Invalid username or password."}), 401

    session["user"] = user
    log_audit_event("user_login", user)
    return jsonify({"authenticated": True, "user": user})


@app.route("/api/auth/logout", methods=["POST"])
def api_auth_logout():
    user = current_user()
    session.pop("user", None)
    if user is not None:
        log_audit_event("user_logout", user)
    return jsonify({"authenticated": False, "user": None})


@app.route("/api/status", methods=["GET"])
def api_status():
    try:
        status = engine.get_status()
        status["auth_user"] = current_user()
        return jsonify(status)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", ""))
    w_u = payload.get("w_uncertainty")
    w_h = payload.get("w_history")
    tau = payload.get("review_threshold")
    log_ticket = bool(payload.get("log_ticket", True))

    try:
        result = engine.predict_query(
            query=query,
            w_uncertainty=float(w_u) if w_u is not None else None,
            w_history=float(w_h) if w_h is not None else None,
            threshold=float(tau) if tau is not None else None,
            log_ticket=log_ticket,
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    payload = request.get_json(silent=True) or {}
    queries = payload.get("queries", [])
    log_ticket = bool(payload.get("log_ticket", True))
    if not isinstance(queries, list) or not queries:
        return jsonify({"error": "Provide a non-empty list of queries."}), 400
    if len(queries) > 100:
        return jsonify({"error": "Batch size is limited to 100 queries per request."}), 400

    try:
        results = engine.predict_batch([str(item) for item in queries], log_ticket=log_ticket)
        review_count = sum(1 for item in results if item["decision"] == "HUMAN REVIEW")
        return jsonify(
            {
                "total": len(results),
                "human_review_count": review_count,
                "auto_accept_count": len(results) - review_count,
                "results": results,
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/feedback", methods=["POST"])
@require_roles("reviewer", "admin")
def api_feedback():
    payload = request.get_json(silent=True) or {}
    user = current_user()
    reviewer_name = user["username"] if user else "staff"
    try:
        is_correct = _parse_bool(payload.get("is_correct"))
        raw_tid = payload.get("ticket_id")
        ticket_id = int(raw_tid) if raw_tid is not None else None
        result = engine.submit_feedback(
            query=str(payload.get("query", "")),
            predicted_intent=str(payload.get("predicted_intent", "")),
            is_correct=is_correct,
            corrected_intent=payload.get("corrected_intent"),
            source=str(payload.get("source", "human_review")),
            telemetry=payload.get("telemetry") if isinstance(payload.get("telemetry"), dict) else None,
            ticket_id=ticket_id,
            reviewer_note=str(payload.get("reviewer_note", "")),
            reviewed_by=reviewer_name,
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/feedback/reset", methods=["POST"])
@require_roles("admin")
def api_feedback_reset():
    user = current_user()
    try:
        reset_feedback_stores()
        init_db()
        log_audit_event("feedback_reset", {"actor": user["username"] if user else "admin"})
        return jsonify({"status": "reset"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/tickets", methods=["GET"])
def api_list_tickets():
    status = request.args.get("status")
    decision = request.args.get("decision")
    try:
        limit = int(request.args.get("limit", 100))
        engine.initialize()
        return jsonify(list_tickets(status=status, decision=decision, limit=limit))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/tickets/<int:ticket_id>/resolve", methods=["POST"])
@require_roles("reviewer", "admin")
def api_resolve_ticket(ticket_id: int):
    payload = request.get_json(silent=True) or {}
    user = current_user()
    reviewer_name = user["username"] if user else "staff"
    try:
        is_correct = _parse_bool(payload.get("is_correct"))
        result = engine.resolve_ticket_by_id(
            ticket_id=ticket_id,
            is_correct=is_correct,
            corrected_intent=payload.get("corrected_intent"),
            reviewer_note=str(payload.get("reviewer_note", "")),
            reviewed_by=reviewer_name,
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/audit-logs", methods=["GET"])
@require_roles("admin")
def api_audit_logs():
    try:
        limit = int(request.args.get("limit", 50))
        engine.initialize()
        return jsonify({"events": list_audit_events(limit=limit)})
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/export/tickets.csv", methods=["GET"])
@require_roles("reviewer", "admin")
def api_export_tickets_csv():
    try:
        engine.initialize()
        csv_body = export_tickets_csv()
        return Response(
            csv_body,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=adaptreview_tickets.csv"},
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    try:
        return jsonify(engine.get_history_overview())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/settings", methods=["POST"])
@require_roles("admin")
def api_settings():
    payload = request.get_json(silent=True) or {}
    user = current_user()
    actor = user["username"] if user else "admin"
    try:
        if payload.get("reset"):
            updated = engine.update_settings(
                DEFAULT_W_UNCERTAINTY,
                DEFAULT_W_HISTORY,
                DEFAULT_REVIEW_THRESHOLD,
                actor=actor,
            )
        else:
            updated = engine.update_settings(
                w_uncertainty=float(payload.get("w_uncertainty", DEFAULT_W_UNCERTAINTY)),
                w_history=float(payload.get("w_history", DEFAULT_W_HISTORY)),
                review_threshold=float(payload.get("review_threshold", DEFAULT_REVIEW_THRESHOLD)),
                actor=actor,
            )
        return jsonify({"settings": updated})
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/retrain", methods=["POST"])
@require_roles("admin")
def api_retrain():
    payload = request.get_json(silent=True) or {}
    user = current_user()
    actor = user["username"] if user else "admin"
    use_improved = bool(payload.get("use_improved_features", False))
    include_corrections = bool(payload.get("include_corrections", True))
    try:
        result = engine.retrain_model(
            use_improved_features=use_improved,
            include_corrections=include_corrections,
            actor=actor,
        )
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/evaluation", methods=["GET"])
def api_get_evaluation():
    try:
        cached = engine.get_cached_evaluation()
        return jsonify({"cached": cached is not None, "report": cached})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/evaluate", methods=["POST"])
@require_roles("admin")
def api_run_evaluation():
    try:
        report = engine.evaluate_benchmark()
        return jsonify({"cached": False, "report": report})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/optimize-threshold", methods=["POST"])
@require_roles("admin")
def api_optimize_threshold():
    payload = request.get_json(silent=True) or {}
    user = current_user()
    actor = user["username"] if user else "admin"
    try:
        target = float(payload.get("target_error_capture", 0.95))
        step = float(payload.get("threshold_step", 0.001))

        if not 0.0 < target <= 1.0:
            return jsonify({"error": "Target error capture must be greater than 0 and at most 1."}), 400
        if not 0.0 < step <= 1.0:
            return jsonify({"error": "Threshold step must be greater than 0 and at most 1."}), 400

        result = engine.optimize_review_threshold(
            target_error_capture=target,
            threshold_step=step,
            actor=actor,
        )
        return jsonify(result)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    print("Initializing AdaptReview (PostgreSQL + BANKING77)...")
    engine.initialize()
    print(
        f"AdaptReview ready | db=postgresql | mode={engine.feature_mode} | "
        f"cached={engine.loaded_from_cache} | intents={len(engine.intent_names)}"
    )
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False, threaded=True)
