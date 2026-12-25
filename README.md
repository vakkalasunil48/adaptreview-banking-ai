# AdaptReview — Adaptive AI Review for Banking Queries

Web application for the mini-project **"Adaptive AI Review for Banking Queries using TF-IDF and Logistic Regression"**, upgrading the single-query CLI prototype into a full-stack Flask web interface with persistent `joblib` model caching, validated human-in-the-loop review, correction logging, and empirical Section IV.C benchmarking over `BANKING77`.

## Project Structure

```text
adaptreview_web/
├── app.py                     # Flask web server & REST API
├── requirements.txt           # Core dependencies (Flask, datasets, scikit-learn, numpy, joblib)
├── adapt_review/
│   ├── __init__.py
│   ├── config.py              # Paths & paper defaults (w_U=0.5, w_R=0.5, tau=0.35)
│   ├── storage.py             # Thread-safe JSON persistence (feedback, corrections, settings)
│   └── engine.py              # BANKING77 loader, TF-IDF + LogisticRegression, triage & benchmark
├── templates/
│   └── index.html             # Multi-tab web UI
├── static/
│   ├── css/style.css          # Dashboard styling
│   └── js/app.js              # Interactive charts, triage, feedback & benchmark UI
├── artifacts/                 # Auto-created on first run: model_bundle.joblib
└── data/                      # Auto-created on first run: feedback_history.json, corrections_log.json
```

## Quick Start (Windows PowerShell)

1. Copy this `adaptreview_web` folder to your project directory (e.g., `C:\Projects\AdaptReview` or `C:\Users\vakka\Desktop\REPORT`).
2. Open PowerShell inside that folder and create/activate a virtual environment (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Start the Flask web server:
   ```powershell
   python app.py
   ```
   - On the first launch, it downloads `banking77` (internet required once), trains the TF-IDF + Logistic Regression pipeline, computes validation-split base error rates, and caches everything in `artifacts/model_bundle.joblib`.
   - Subsequent launches load directly from `model_bundle.joblib` in seconds.
5. Open your browser at:
   ```text
   http://127.0.0.1:5000
   ```

## Implemented Web Features & Paper Code-Audit Fixes

- **Query Triage Console**: Classifies customer banking queries across all 77 intents, displays top-5 posterior probabilities, confidence $C(x)$, uncertainty $U(x)$, pooled $R_{\text{hist}}(\hat{y})$, review score $S(x)$, and plots the query on the 2D $(U, R_{\text{hist}})$ decision region diagram.
- **L1 (No Test-Split Leakage)**: Carves a stratified 20% validation split (`8,002` train / `2,001` validation) from `BANKING77` `train` to estimate $R_{\text{base}}(c)$, keeping the `3,080`-query `test` split strictly for clean evaluation.
- **L2 & L3 (Validated Feedback + Retraining Log)**: Validates human verification before incrementing `total_reviewed` in `data/feedback_history.json` and logs verified `(query, corrected_intent)` pairs to `data/corrections_log.json` for one-click retraining.
- **L4 (Negation-Preserving Bigrams)**: Optional retraining toggle using `stop_words=None` and `ngram_range=(1, 2)` to preserve negations (`"not"`, `"no"`) and phrases like `"exchange rate"`.
- **L5 (Auto-Accept Auditing)**: Allows operators to audit/override `AUTO ACCEPT` predictions and highlights a 5% random audit sample.
- **L6 & L7 (Configurable Gate + Flask/joblib)**: Interactive sliders for $w_U$, $w_R$, and $\tau$ (with one-click reset to paper defaults `0.5 / 0.5 / 0.35`), batch triage, and Section IV.C benchmark comparison (`No Review`, `Random Review`, `Confidence-Only`, `AdaptReview`) with Overall Accuracy, Macro/Weighted F1, and ECE.
