const state = {
    intents: [],
    currentPrediction: null,
    authUser: null,
    lastOptimizedTau: null,
    settings: {
        w_uncertainty: 0.5,
        w_history: 0.5,
        review_threshold: 0.35,
    },
};

function showToast(message, isError = false) {
    const el = document.getElementById("toast");
    el.textContent = message;
    el.className = isError ? "toast toast-error" : "toast";
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
        el.classList.add("hidden");
    }, 4200);
}

async function apiJson(url, options = {}) {
    const res = await fetch(url, {
        headers: { "Content-Type": "application/json" },
        ...options,
    });
    const data = await res.json();
    if (!res.ok) {
        if (res.status === 401) {
            openLoginModal();
        }
        throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
}

function pct(value, digits = 2) {
    return `${(Number(value) * 100).toFixed(digits)}%`;
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
}

// ---------- Auth Modal & Header State ----------
function updateAuthUI(user) {
    state.authUser = user || null;
    const pillAuth = document.getElementById("pillAuth");
    const openBtn = document.getElementById("openLoginBtn");
    const logoutBtn = document.getElementById("logoutBtn");

    if (state.authUser) {
        pillAuth.textContent = `${state.authUser.username} (${state.authUser.role.toUpperCase()})`;
        pillAuth.className = "pill pill-auth-ok";
        openBtn.classList.add("hidden");
        logoutBtn.classList.remove("hidden");
    } else {
        pillAuth.textContent = "Guest (Read-Only)";
        pillAuth.className = "pill pill-neutral";
        openBtn.classList.remove("hidden");
        logoutBtn.classList.add("hidden");
    }
}

function openLoginModal() {
    document.getElementById("loginModal").classList.remove("hidden");
    document.getElementById("loginUsername").focus();
}

function closeLoginModal() {
    document.getElementById("loginModal").classList.add("hidden");
}

document.getElementById("openLoginBtn").addEventListener("click", openLoginModal);
document.getElementById("closeLoginBtn").addEventListener("click", closeLoginModal);
document.getElementById("fillReviewerBtn").addEventListener("click", () => {
    document.getElementById("loginUsername").value = "reviewer";
    document.getElementById("loginPassword").value = "";
    document.getElementById("loginPassword").focus();
});
document.getElementById("fillAdminBtn").addEventListener("click", () => {
    document.getElementById("loginUsername").value = "admin";
    document.getElementById("loginPassword").value = "";
    document.getElementById("loginPassword").focus();
});

document.getElementById("submitLoginBtn").addEventListener("click", async () => {
    const username = document.getElementById("loginUsername").value.trim();
    const password = document.getElementById("loginPassword").value;
    try {
        const res = await fetch("/api/auth/login", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username, password }),
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Sign-in failed.");
        }
        updateAuthUI(data.user);
        closeLoginModal();
        showToast(`Signed in as ${data.user.username} (${data.user.role}).`);
    } catch (err) {
        showToast(err.message, true);
    }
});

document.getElementById("logoutBtn").addEventListener("click", async () => {
    try {
        await apiJson("/api/auth/logout", { method: "POST", body: "{}" });
        updateAuthUI(null);
        showToast("Signed out.");
    } catch (err) {
        showToast(err.message, true);
    }
});

// ---------- Tabs ----------
document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`tab-${target}`).classList.add("active");

        if (target === "history") {
            loadHistory();
            loadTickets();
        } else if (target === "benchmark") {
            loadCachedEvaluation();
        }
    });
});

// ---------- Initialization ----------
async function loadStatus() {
    try {
        const data = await apiJson("/api/status");
        state.intents = data.intent_names || [];
        state.settings = data.settings;
        updateAuthUI(data.auth_user || null);

        const modeLabel =
            data.feature_mode === "improved_bigram_negation"
                ? "Bigrams + Negation Kept"
                : "Baseline Unigram TF-IDF";
        document.getElementById("pillMode").textContent = `${modeLabel} • PostgreSQL`;
        document.getElementById("pillDataset").textContent =
            `${data.dataset.name} (${data.dataset.train_fit_count}/${data.dataset.val_profile_count}/${data.dataset.test_eval_count})`;
        document.getElementById("pillReviews").textContent =
            `${data.feedback_summary.total_human_reviewed} Human Reviews (${data.feedback_summary.corrections_log_count} Logged)`;

        syncSettingsSliders(data.settings);
        populateIntentDropdown("");
    } catch (err) {
        showToast(`Failed to load status: ${err.message}`, true);
    }
}

function syncSettingsSliders(settings) {
    const wU = Number(settings.w_uncertainty).toFixed(2);
    const wH = Number(settings.w_history).toFixed(2);
    const tau = Number(settings.review_threshold).toFixed(2);
    document.getElementById("rangeWU").value = wU;
    document.getElementById("rangeTau").value = tau;
    document.getElementById("lblWU").textContent = wU;
    document.getElementById("lblWH").textContent = wH;
    document.getElementById("lblTau").textContent = tau;
}

function populateIntentDropdown(filterText) {
    const select = document.getElementById("intentSelect");
    const term = filterText.trim().toLowerCase();
    const filtered = state.intents.filter((name) => name.toLowerCase().includes(term));

    select.innerHTML = "";
    filtered.forEach((intent) => {
        const opt = document.createElement("option");
        opt.value = intent;
        opt.textContent = intent;
        select.appendChild(opt);
    });
    if (filtered.length > 0) {
        select.selectedIndex = 0;
    }
}

// ---------- Single Query Triage ----------
document.querySelectorAll(".chip[data-query]").forEach((chip) => {
    chip.addEventListener("click", () => {
        document.getElementById("queryInput").value = chip.dataset.query;
        runPrediction();
    });
});

document.getElementById("analyzeBtn").addEventListener("click", runPrediction);
document.getElementById("queryInput").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        runPrediction();
    }
});

async function runPrediction() {
    const query = document.getElementById("queryInput").value.trim();
    if (!query) {
        showToast("Please enter a banking customer query.", true);
        return;
    }

    const btn = document.getElementById("analyzeBtn");
    btn.disabled = true;
    btn.textContent = "Analyzing...";

    try {
        const result = await apiJson("/api/predict", {
            method: "POST",
            body: JSON.stringify({ query }),
        });
        state.currentPrediction = result;
        renderPrediction(result);
    } catch (err) {
        showToast(err.message, true);
    } finally {
        btn.disabled = false;
        btn.textContent = "Analyze Query";
    }
}

function renderPrediction(res) {
    document.getElementById("resultEmpty").classList.add("hidden");
    document.getElementById("resultContainer").classList.remove("hidden");

    const piiBanner = document.getElementById("piiBanner");
    if (res.pii_masked) {
        piiBanner.classList.remove("hidden");
        piiBanner.textContent = `PII Redacted Before Logging (${res.pii_types.join(", ")}): "${res.query}"`;
    } else {
        piiBanner.classList.add("hidden");
    }

    document.getElementById("resIntent").textContent = res.predicted_intent;
    const ticketTxt = res.ticket_id ? `Ticket #${res.ticket_id} • ` : "";
    document.getElementById("resMeta").textContent =
        `${ticketTxt}Class #${res.predicted_id} • Inference latency: ${res.latency_ms} ms • Mode: ${res.feature_mode}`;

    const badge = document.getElementById("resDecisionBadge");
    const isReview = res.decision === "HUMAN REVIEW";
    badge.textContent = res.decision;
    badge.className = `decision-badge ${isReview ? "badge-review" : "badge-accept"}`;

    const auditTag = document.getElementById("resAuditTag");
    if (res.audit_sampled) {
        auditTag.classList.remove("hidden");
    } else {
        auditTag.classList.add("hidden");
    }

    document.getElementById("kpiConfidence").textContent = pct(res.confidence);
    document.getElementById("kpiUncertainty").textContent = pct(res.uncertainty);
    document.getElementById("kpiHistRate").textContent = pct(res.historical_rate);
    document.getElementById("kpiHistSub").textContent =
        `Val ${res.counts.val_wrong}/${res.counts.val_total} + Human ${res.counts.human_wrong}/${res.counts.human_reviewed}`;
    document.getElementById("kpiScore").textContent = pct(res.review_score);

    const wU = res.weights.w_uncertainty;
    const wH = res.weights.w_history;
    const tau = res.weights.review_threshold;
    document.getElementById("kpiThresholdSub").textContent = `Threshold τ = ${tau.toFixed(2)}`;
    document.getElementById("formulaText").textContent = `${wU.toFixed(2)}·U(x) + ${wH.toFixed(2)}·R_hist`;
    document.getElementById("scoreMarkerLabel").textContent =
        `S = ${res.review_score.toFixed(3)} ${isReview ? "≥" : "<"} ${tau.toFixed(2)}`;

    const fillEl = document.getElementById("scoreFill");
    fillEl.style.width = `${Math.min(100, Math.max(0, res.review_score * 100))}%`;
    fillEl.style.background = isReview ? "#d97706" : "#059669";

    const thresholdLine = document.getElementById("thresholdLine");
    thresholdLine.style.left = `${Math.min(100, Math.max(0, tau * 100))}%`;

    const top5List = document.getElementById("top5List");
    top5List.innerHTML = "";
    res.top_predictions.forEach((item) => {
        const row = document.createElement("div");
        row.className = "top5-item";
        row.innerHTML = `
            <div class="top5-row">
                <span>${escapeHtml(item.intent)}</span>
                <strong>${pct(item.probability)}</strong>
            </div>
            <div class="top5-bar-bg">
                <div class="top5-bar-fill" style="width: ${Math.min(100, item.probability * 100)}%"></div>
            </div>
        `;
        top5List.appendChild(row);
    });

    renderDecisionRegionPlot(res.uncertainty, res.historical_rate, wU, wH, tau, isReview);

    const reviewControls = document.getElementById("reviewControls");
    const toggleAuditBtn = document.getElementById("toggleAuditBtn");
    const correctionBox = document.getElementById("correctionBox");
    const doneBanner = document.getElementById("reviewDoneBanner");

    correctionBox.classList.add("hidden");
    doneBanner.classList.add("hidden");
    document.getElementById("intentSearch").value = "";
    populateIntentDropdown("");

    if (isReview) {
        document.getElementById("reviewCardTitle").textContent = "Human Review Required";
        document.getElementById("reviewPromptText").textContent =
            "Score S(x) ≥ τ. Staff verification updates feedback_history and resolves the PostgreSQL ticket:";
        reviewControls.classList.remove("hidden");
        toggleAuditBtn.classList.add("hidden");
    } else {
        document.getElementById("reviewCardTitle").textContent = "Auto-Accepted Prediction";
        document.getElementById("reviewPromptText").textContent = res.audit_sampled
            ? "Selected for 5% random quality audit (Audit Fix L5). Staff may verify or correct this prediction."
            : "Score S(x) < τ. Prediction auto-accepted. Staff can use Audit Auto-Accept to manually verify.";
        reviewControls.classList.add("hidden");
        toggleAuditBtn.classList.remove("hidden");
        toggleAuditBtn.textContent = res.audit_sampled ? "Perform Random Audit" : "Audit Auto-Accept";
    }
}

function renderDecisionRegionPlot(u, rHist, wU, wH, tau, isReview) {
    const W = 360;
    const H = 250;
    const pad = { left: 46, right: 18, top: 16, bottom: 38 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    const toX = (val) => pad.left + Math.min(1, Math.max(0, val)) * pw;
    const toY = (val) => pad.top + (1 - Math.min(1, Math.max(0, val))) * ph;

    const pts = [];
    if (wH > 1e-6) {
        const yAt0 = tau / wH;
        const yAt1 = (tau - wU) / wH;
        if (yAt0 >= 0 && yAt0 <= 1) pts.push([0, yAt0]);
        if (yAt1 >= 0 && yAt1 <= 1) pts.push([1, yAt1]);
    }
    if (wU > 1e-6) {
        const xAt0 = tau / wU;
        const xAt1 = (tau - wH) / wU;
        if (xAt0 > 0 && xAt0 < 1) pts.push([xAt0, 0]);
        if (xAt1 > 0 && xAt1 < 1) pts.push([xAt1, 1]);
    }
    pts.sort((a, b) => a[0] - b[0]);

    let lineSvg = "";
    const eqText = `${wU.toFixed(2)}U + ${wH.toFixed(2)}R = ${tau.toFixed(2)}`;
    if (pts.length >= 2) {
        const p1 = pts[0];
        const p2 = pts[pts.length - 1];
        lineSvg = `<line x1="${toX(p1[0])}" y1="${toY(p1[1])}" x2="${toX(p2[0])}" y2="${toY(p2[1])}" stroke="#1d4ed8" stroke-width="2.5" stroke-dasharray="6 4" />`;
    }
    document.getElementById("boundaryEquation").textContent = eqText;

    const qx = toX(u);
    const qy = toY(rHist);
    const dotColor = isReview ? "#dc2626" : "#059669";

    const svg = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="250" role="img" aria-label="Decision region plot">
        <rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="#f8fafc" stroke="#cbd5e1" />
        ${[0.2, 0.4, 0.6, 0.8].map((t) => `
            <line x1="${toX(t)}" y1="${pad.top}" x2="${toX(t)}" y2="${pad.top + ph}" stroke="#e2e8f0" stroke-width="1" />
            <line x1="${pad.left}" y1="${toY(t)}" x2="${pad.left + pw}" y2="${toY(t)}" stroke="#e2e8f0" stroke-width="1" />
        `).join("")}
        ${lineSvg}
        <text x="${pad.left + 8}" y="${pad.top + 18}" font-size="11" font-weight="700" fill="#b45309">HUMAN REVIEW (S ≥ ${tau.toFixed(2)})</text>
        <text x="${pad.left + 8}" y="${pad.top + ph - 8}" font-size="11" font-weight="700" fill="#047857">AUTO ACCEPT (S &lt; ${tau.toFixed(2)})</text>
        <circle cx="${qx}" cy="${qy}" r="7" fill="${dotColor}" stroke="#ffffff" stroke-width="2.5" />
        <text x="${Math.min(W - 85, qx + 10)}" y="${Math.max(pad.top + 16, qy - 8)}" font-size="11" font-weight="700" fill="#0f172a">
            Query (${u.toFixed(2)}, ${rHist.toFixed(2)})
        </text>
        <text x="${pad.left + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#475569">Prediction Uncertainty U(x)</text>
        <text x="14" y="${pad.top + ph / 2}" text-anchor="middle" font-size="11" fill="#475569" transform="rotate(-90 14 ${pad.top + ph / 2})">Historical Rate R_hist</text>
        <text x="${pad.left}" y="${pad.top + ph + 14}" font-size="10" fill="#64748b">0.0</text>
        <text x="${pad.left + pw}" y="${pad.top + ph + 14}" text-anchor="end" font-size="10" fill="#64748b">1.0</text>
        <text x="${pad.left - 6}" y="${pad.top + ph + 3}" text-anchor="end" font-size="10" fill="#64748b">0.0</text>
        <text x="${pad.left - 6}" y="${pad.top + 8}" text-anchor="end" font-size="10" fill="#64748b">1.0</text>
    </svg>`;
    document.getElementById("decisionPlotWrap").innerHTML = svg;
}

// ---------- Human Review & Correction ----------
document.getElementById("toggleAuditBtn").addEventListener("click", () => {
    document.getElementById("reviewControls").classList.remove("hidden");
    document.getElementById("toggleAuditBtn").classList.add("hidden");
});

document.getElementById("btnConfirmYes").addEventListener("click", () => submitHumanFeedback(true, null));
document.getElementById("btnMarkNo").addEventListener("click", () => {
    document.getElementById("correctionBox").classList.remove("hidden");
    document.getElementById("intentSearch").focus();
});
document.getElementById("btnCancelCorrection").addEventListener("click", () => {
    document.getElementById("correctionBox").classList.add("hidden");
});
document.getElementById("intentSearch").addEventListener("input", (e) => {
    populateIntentDropdown(e.target.value);
});
document.getElementById("btnSubmitCorrection").addEventListener("click", () => {
    const corrected = document.getElementById("intentSelect").value;
    if (!corrected) {
        showToast("Please select the true BANKING77 intent.", true);
        return;
    }
    submitHumanFeedback(false, corrected);
});

async function submitHumanFeedback(isCorrect, correctedIntent) {
    const pred = state.currentPrediction;
    if (!pred) return;

    const source = pred.decision === "HUMAN REVIEW" ? "human_review" : "auto_accept_audit";
    try {
        const resp = await apiJson("/api/feedback", {
            method: "POST",
            body: JSON.stringify({
                ticket_id: pred.ticket_id,
                query: pred.query,
                predicted_intent: pred.predicted_intent,
                is_correct: isCorrect,
                corrected_intent: correctedIntent,
                source,
                telemetry: {
                    confidence: pred.confidence,
                    uncertainty: pred.uncertainty,
                    historical_rate: pred.historical_rate,
                    review_score: pred.review_score,
                    decision: pred.decision,
                },
            }),
        });

        document.getElementById("correctionBox").classList.add("hidden");
        document.getElementById("reviewControls").classList.add("hidden");
        const doneBanner = document.getElementById("reviewDoneBanner");
        doneBanner.classList.remove("hidden");
        doneBanner.textContent = isCorrect
            ? `Confirmed "${pred.predicted_intent}" by ${resp.reviewed_by}. Pooled R_hist = ${pct(resp.updated_historical_rate)}.`
            : `Marked WRONG & corrected to "${correctedIntent}" by ${resp.reviewed_by}. Pooled R_hist = ${pct(resp.updated_historical_rate)}.`;

        await loadStatus();
        showToast("Verification saved to Cloud PostgreSQL.");
    } catch (err) {
        showToast(err.message, true);
    }
}

// ---------- Tab 2: Tickets, History & Retraining ----------
document.getElementById("refreshHistoryBtn").addEventListener("click", loadHistory);
document.getElementById("refreshTicketsBtn").addEventListener("click", loadTickets);
document.getElementById("ticketStatusFilter").addEventListener("change", loadTickets);
document.getElementById("exportCsvBtn").addEventListener("click", async () => {
    try {
        const res = await fetch("/api/export/tickets.csv");
        if (!res.ok) {
            if (res.status === 401) openLoginModal();
            const err = await res.json();
            throw new Error(err.error || "Export failed.");
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "adaptreview_tickets.csv";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
    } catch (err) {
        showToast(err.message, true);
    }
});

async function loadTickets() {
    try {
        const status = document.getElementById("ticketStatusFilter").value;
        const qs = status ? `?status=${encodeURIComponent(status)}&limit=50` : "?limit=50";
        const data = await apiJson(`/api/tickets${qs}`);
        const s = data.summary;
        document.getElementById("ticketSummaryHint").textContent =
            `Total: ${s.total} | Pending: ${s.pending_review} | Auto-Accepted: ${s.auto_accepted} | Resolved: ${s.resolved}`;

        const tbody = document.getElementById("ticketQueueBody");
        if (!data.tickets.length) {
            tbody.innerHTML = '<tr><td colspan="6" class="muted-cell">No tickets match this filter yet.</td></tr>';
            return;
        }
        tbody.innerHTML = data.tickets
            .map((t) => {
                let badgeClass = "badge-neutral";
                if (t.status === "RESOLVED") badgeClass = "badge-accept";
                else if (t.status === "PENDING_REVIEW") badgeClass = "badge-review";
                const piiNote = t.pii_masked ? ` <span class="audit-tag">PII Masked</span>` : "";
                return `
                <tr>
                    <td>#${t.id}</td>
                    <td>${escapeHtml(t.query)}${piiNote}</td>
                    <td><code>${escapeHtml(t.predicted_intent)}</code></td>
                    <td>${pct(t.review_score, 1)}</td>
                    <td><span class="decision-badge ${badgeClass}">${escapeHtml(t.status)}</span></td>
                    <td>${escapeHtml(t.reviewed_by || "—")}</td>
                </tr>`;
            })
            .join("");
    } catch (err) {
        showToast(err.message, true);
    }
}

async function loadHistory() {
    try {
        const data = await apiJson("/api/history");
        const profileBody = document.getElementById("intentProfileBody");
        if (!data.intent_profiles.length) {
            profileBody.innerHTML = '<tr><td colspan="5" class="muted-cell">No error or review records yet.</td></tr>';
        } else {
            profileBody.innerHTML = data.intent_profiles
                .slice(0, 50)
                .map(
                    (row) => `
                <tr>
                    <td><code>${escapeHtml(row.intent)}</code></td>
                    <td>${row.val_wrong} / ${row.val_total}</td>
                    <td>${pct(row.base_rate)}</td>
                    <td>${row.human_wrong} / ${row.human_reviewed}</td>
                    <td><strong>${pct(row.historical_rate)}</strong></td>
                </tr>`
                )
                .join("");
        }

        document.getElementById("logCountHint").textContent = `${data.total_log_entries} entries`;
        const logBody = document.getElementById("correctionsLogBody");
        if (!data.corrections_log.length) {
            logBody.innerHTML = '<tr><td colspan="5" class="muted-cell">No verified queries logged yet.</td></tr>';
        } else {
            logBody.innerHTML = data.corrections_log
                .map(
                    (entry) => `
                <tr>
                    <td>${escapeHtml(entry.query)}</td>
                    <td><code>${escapeHtml(entry.predicted_intent)}</code></td>
                    <td>${entry.is_correct ? '<span class="decision-badge badge-accept">CORRECT</span>' : '<span class="decision-badge badge-review">WRONG</span>'}</td>
                    <td>${entry.corrected_intent ? `<code>${escapeHtml(entry.corrected_intent)}</code>` : "—"}</td>
                    <td>${escapeHtml(entry.reviewed_by || entry.source || "staff")}</td>
                </tr>`
                )
                .join("");
        }
    } catch (err) {
        showToast(err.message, true);
    }
}

document.getElementById("retrainBtn").addEventListener("click", async () => {
    const btn = document.getElementById("retrainBtn");
    btn.disabled = true;
    btn.textContent = "Retraining...";
    try {
        const resp = await apiJson("/api/retrain", {
            method: "POST",
            body: JSON.stringify({
                include_corrections: document.getElementById("chkIncludeCorrections").checked,
                use_improved_features: document.getElementById("chkImprovedBigrams").checked,
            }),
        });
        await loadStatus();
        await loadHistory();
        showToast(
            `Model retrained (${resp.feature_mode}) in ${resp.elapsed_ms} ms using ${resp.corrections_used} verified feedback entries.`
        );
    } catch (err) {
        showToast(err.message, true);
    } finally {
        btn.disabled = false;
        btn.textContent = "Retrain & Update joblib Cache";
    }
});

document.getElementById("resetFeedbackBtn").addEventListener("click", async () => {
    if (!window.confirm("Reset all persistent human review counts and correction logs?")) return;
    try {
        await apiJson("/api/feedback/reset", { method: "POST", body: "{}" });
        await loadStatus();
        await loadHistory();
        showToast("Feedback history and correction logs reset.");
    } catch (err) {
        showToast(err.message, true);
    }
});

// ---------- Tab 3: Benchmark Evaluation ----------
document.getElementById("runBenchmarkBtn").addEventListener("click", async () => {
    const btn = document.getElementById("runBenchmarkBtn");
    btn.disabled = true;
    btn.textContent = "Evaluating 3,080 queries...";
    try {
        const data = await apiJson("/api/evaluate", { method: "POST", body: "{}" });
        renderBenchmark(data.report);
        showToast(`Benchmark complete in ${data.report.elapsed_ms} ms.`);
    } catch (err) {
        showToast(err.message, true);
    } finally {
        btn.disabled = false;
        btn.textContent = "Run Full Benchmark (Admin)";
    }
});

async function loadCachedEvaluation() {
    try {
        const data = await apiJson("/api/evaluation");
        if (data.report) {
            renderBenchmark(data.report);
        }
    } catch (err) {
        showToast(err.message, true);
    }
}

function renderBenchmark(report) {
    document.getElementById("benchmarkResults").classList.remove("hidden");
    document.getElementById("evalMeta").textContent =
        `Evaluated ${report.test_size} test queries • Mode: ${report.feature_mode} • Gate: w_U=${report.gate_parameters.w_uncertainty}, w_R=${report.gate_parameters.w_history}, τ=${report.gate_parameters.review_threshold} • Latency: ${report.elapsed_ms} ms`;

    const cm = report.classifier_metrics;
    const strip = document.getElementById("classifierMetricsStrip");
    const items = [
        ["Overall Accuracy", pct(cm.overall_accuracy)],
        ["Macro Precision", pct(cm.macro_precision)],
        ["Macro Recall", pct(cm.macro_recall)],
        ["Macro F1", pct(cm.macro_f1)],
        ["Weighted F1", pct(cm.weighted_f1)],
        ["ECE (10 bins)", cm.ece.toFixed(4)],
    ];
    strip.innerHTML = items
        .map(
            ([label, val]) => `
        <div class="metric-card">
            <span class="kpi-label">${label}</span>
            <span class="kpi-value">${val}</span>
        </div>`
        )
        .join("");

    const triageBody = document.getElementById("triageComparisonBody");
    triageBody.innerHTML = report.triage_comparison
        .map(
            (row) => `
        <tr>
            <td><strong>${escapeHtml(row.policy)}</strong></td>
            <td>${pct(row.review_rate)} (${row.reviewed_count})</td>
            <td>${row.auto_accept_accuracy != null ? pct(row.auto_accept_accuracy) : "N/A"}</td>
            <td>${row.errors_caught} / ${row.errors_total} (${pct(row.error_capture_rate)})</td>
        </tr>`
        )
        .join("");

    const chartWrap = document.getElementById("triageBarChart");
    const maxCap = Math.max(0.01, ...report.triage_comparison.map((r) => r.error_capture_rate));
    chartWrap.innerHTML = report.triage_comparison
        .map(
            (r) => `
        <div class="top5-item" style="margin-bottom: 8px;">
            <div class="top5-row">
                <span>${escapeHtml(r.policy)} — Errors Caught</span>
                <strong>${pct(r.error_capture_rate)}</strong>
            </div>
            <div class="top5-bar-bg">
                <div class="top5-bar-fill" style="width:${(r.error_capture_rate / maxCap) * 100}%; background:${r.policy.startsWith("AdaptReview") ? "#059669" : "#64748b"}"></div>
            </div>
        </div>`
        )
        .join("");

    const errBody = document.getElementById("topErrorIntentsBody");
    errBody.innerHTML = report.top_error_intents
        .map(
            (row) => `
        <tr>
            <td><code>${escapeHtml(row.intent)}</code></td>
            <td>${row.test_wrong} / ${row.test_predicted}</td>
            <td><strong>${pct(row.test_error_rate)}</strong></td>
            <td>${pct(row.val_base_rate)}</td>
        </tr>`
        )
        .join("");
}

// ---------- Tab 4: Batch, Settings & Optimizer ----------
const DEMO_BATCH = [
    "Where is my new debit card that I ordered two weeks ago?",
    "When will my card be delivered to my address?",
    "I got charged the wrong exchange rate on my card purchase in Spain",
    "What is the current exchange rate between USD and EUR?",
    "My card 4532 1234 5678 9010 is not working and payment was declined",
    "Why was I charged a fee for withdrawing cash at an ATM?",
];

document.getElementById("loadDemoBatchBtn").addEventListener("click", () => {
    document.getElementById("batchInput").value = DEMO_BATCH.join("\n");
});

document.getElementById("runBatchBtn").addEventListener("click", async () => {
    const lines = document
        .getElementById("batchInput")
        .value.split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean);
    if (!lines.length) {
        showToast("Enter at least one query for batch triage.", true);
        return;
    }

    try {
        const data = await apiJson("/api/batch-predict", {
            method: "POST",
            body: JSON.stringify({ queries: lines }),
        });
        document.getElementById("batchSummary").textContent =
            `Total: ${data.total} | Auto Accept: ${data.auto_accept_count} | Human Review: ${data.human_review_count}`;

        const tbody = document.getElementById("batchResultsBody");
        tbody.innerHTML = data.results
            .map(
                (r) => `
            <tr>
                <td>${escapeHtml(r.query)}</td>
                <td><code>${escapeHtml(r.predicted_intent)}</code></td>
                <td>${pct(r.uncertainty, 1)}</td>
                <td>${pct(r.historical_rate, 1)}</td>
                <td><strong>${pct(r.review_score, 1)}</strong></td>
                <td><span class="decision-badge ${r.decision === "HUMAN REVIEW" ? "badge-review" : "badge-accept"}">${r.decision}</span></td>
            </tr>`
            )
            .join("");
    } catch (err) {
        showToast(err.message, true);
    }
});

document.getElementById("rangeWU").addEventListener("input", (e) => {
    const wU = Number(e.target.value);
    const wH = Math.max(0, 1 - wU);
    document.getElementById("lblWU").textContent = wU.toFixed(2);
    document.getElementById("lblWH").textContent = wH.toFixed(2);
});

document.getElementById("rangeTau").addEventListener("input", (e) => {
    document.getElementById("lblTau").textContent = Number(e.target.value).toFixed(2);
});

document.getElementById("rangeOptTarget").addEventListener("input", (e) => {
    document.getElementById("lblOptTarget").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
});

document.getElementById("saveSettingsBtn").addEventListener("click", async () => {
    const wU = Number(document.getElementById("rangeWU").value);
    const wH = Number((1 - wU).toFixed(4));
    const tau = Number(document.getElementById("rangeTau").value);
    try {
        const resp = await apiJson("/api/settings", {
            method: "POST",
            body: JSON.stringify({
                w_uncertainty: wU,
                w_history: wH,
                review_threshold: tau,
            }),
        });
        state.settings = resp.settings;
        syncSettingsSliders(resp.settings);
        showToast("Review gate parameters saved.");
    } catch (err) {
        showToast(err.message, true);
    }
});

document.getElementById("resetSettingsBtn").addEventListener("click", async () => {
    try {
        const resp = await apiJson("/api/settings", {
            method: "POST",
            body: JSON.stringify({ reset: true }),
        });
        state.settings = resp.settings;
        syncSettingsSliders(resp.settings);
        showToast("Parameters reset to paper defaults (0.50 / 0.50 / 0.35).");
    } catch (err) {
        showToast(err.message, true);
    }
});

document.getElementById("runOptimizerBtn").addEventListener("click", async () => {
    const target = Number(document.getElementById("rangeOptTarget").value);
    const btn = document.getElementById("runOptimizerBtn");
    btn.disabled = true;
    btn.textContent = "Optimizing...";
    try {
        const data = await apiJson("/api/optimize-threshold", {
            method: "POST",
            body: JSON.stringify({ target_error_capture: target, threshold_step: 0.005 }),
        });
        state.lastOptimizedTau = data.optimal_threshold;
        document.getElementById("applyOptimizedBtn").classList.remove("hidden");
        document.getElementById("optimizerResultBox").textContent =
            `Optimal τ = ${data.optimal_threshold.toFixed(3)} • Captures ${data.errors_caught}/${data.errors_total} errors (${pct(data.achieved_error_capture)}) at ${pct(data.review_rate)} review rate (${data.auto_accept_accuracy != null ? pct(data.auto_accept_accuracy) : "N/A"} auto-accept acc).`;
    } catch (err) {
        showToast(err.message, true);
    } finally {
        btn.disabled = false;
        btn.textContent = "Find Optimal τ";
    }
});

document.getElementById("applyOptimizedBtn").addEventListener("click", async () => {
    if (state.lastOptimizedTau == null) return;
    const wU = Number(state.settings.w_uncertainty);
    const wH = Number(state.settings.w_history);
    try {
        const resp = await apiJson("/api/settings", {
            method: "POST",
            body: JSON.stringify({
                w_uncertainty: wU,
                w_history: wH,
                review_threshold: state.lastOptimizedTau,
            }),
        });
        state.settings = resp.settings;
        syncSettingsSliders(resp.settings);
        showToast(`Applied optimal threshold τ = ${resp.settings.review_threshold.toFixed(3)}.`);
    } catch (err) {
        showToast(err.message, true);
    }
});

loadStatus();
