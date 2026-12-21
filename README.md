# AI SOC Analyst

An AI system that helps security teams handle phishing emails and security
alerts: it classifies phishing emails, triages alerts by severity, maps them
to MITRE ATT&CK techniques, and writes incident reports — with a Flask
dashboard for the analyst.

## Problem

SOC (Security Operations Centre) analysts face thousands of alerts and
suspicious emails every day. Most are noise; the real attacks hide inside.
Manual triage is slow, and alert fatigue means genuine incidents get missed.
This project builds an AI assistant that does the first pass: classify,
prioritise, explain, and report — so the analyst spends time on real threats.

## What it does (5 parts)

1. **Phishing classifier** — fine-tuned small model (QLoRA) on phishing emails.
2. **Alert triage** — severity scoring, deduplication, prioritisation queue.
3. **RAG over MITRE ATT&CK** — maps each alert to ATT&CK techniques for context.
4. **Incident report generator** — LLM writes a structured report per incident.
5. **Flask dashboard** — triage queue, confidence scores, reports, metrics.

## Tech stack

Python, Hugging Face Transformers, QLoRA (Unsloth) on Google Colab GPU,
scikit-learn (baselines), FAISS/ChromaDB (RAG vector store), Flask,
MITRE ATT&CK STIX data.

## Datasets

- Kaggle phishing-email dataset (baseline + classifier training)
- PhishTank (phishing URLs)
- Enron spam / Nazario phishing corpus
- CIC-IDS2017 (network alerts for triage testing)
- MITRE ATT&CK enterprise STIX (techniques, tactics, mitigations)

## Baseline results (Week 1)

TF-IDF (1–2 grams, 20,000 features) + Logistic Regression, stratified
80/10/10 split (seed 42), evaluated on the validation set only.
Test set stays untouched until final evaluation.

| Metric    | Score |
|-----------|-------|
| Precision | 0.987   |
| Recall    | 0.9923   |
| F1        | 0.9896   |
| ROC-AUC   | 0.999   |

## Status

Work in progress — Week 1: setup, data, baseline.

Phishing emails asli emails se chhoti hoti hain (median 389 vs 779 characters).
Dataset mein URLs aur punctuation nahi hai, is liye model sirf alfaz use karta hai.
Class balance qareeb qareeb barabar hai (52% phishing, 48% asli).


Top phishing words CNN newsletter links hain, top legit words Enron/python-dev hain — dataset source bias rakhta hai.
Model alfaz se source pehchanta hai, is liye validation score asal duniya se uncha hai.
Agla step: doosre dataset par test kar ke dekhna ke model wahan bhi chalta hai ya nahi.

## Day 4 — XGBoost baseline vs Logistic Regression

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (Day 1) | 0.987 | 0.9923 | 0.9896 | 0.999 |
| XGBoost (Day 4) | 0.9736 | 0.9916 | 0.9825 | 0.9983 |

Confusion matrix (XGBoost): [[3808, 115], [36, 4249]]

### Findings
- Logistic Regression beat XGBoost on the same TF-IDF features and split. On sparse text data, a simple linear model can outperform tree-based models.
- The F1 gap is small, but XGBoost produced about double the false alarms (115 vs 56 legitimate emails flagged as phishing). In a SOC, false alarms cost analyst time, so this difference matters.
- The 36 missed phishing emails looked like legitimate newsletters (parcel delivery notices, bank alerts, workshop announcements, non-English text), which is why the model let them through.

## Datasets

| Dataset | Source | Size | Use |
|---|---|---|---|
| Phishing emails | Kaggle | 82,078 emails | Train/validation/test for phishing classification |
| MITRE ATT&CK Enterprise | mitre-attack GitHub | enterprise-attack.json | Week 3 RAG knowledge base for alert triage |
| PhishTank | phishtank.org | Pending (registration disabled) | Verified phishing URLs for cross-dataset test |
| CIC-IDS2017 | University of New Brunswick | Sample only | Network intrusion data for later experiments |

 Day 6: word-length check on train split only; 95th percentile ~624 tokens (est.), so max_len=512 chosen for Week 2 fine-tuning. Test set untouched.

 Week 1 summary: Logistic Regression F1 0.9896 beat XGBoost F1 0.9825 with half the false alarms (56 vs 115). Dataset source bias found — CNN links lean phishing, Enron leans legitimate — so scores are inflated. max_len=512 chosen for Week 2 fine-tuning. Test set untouched.

Week 2 — DistilBERT fine-tuning
Fine-tuned DistilBERT (max_len 512, 1 epoch, Colab T4) on the train split (65,662 emails).
Validation file used in this run: 5,333 emails (2,537 legit, 2,796 phishing) — this is smaller than the Week 1 validation split (8,208), so the comparison below is indicative, not same-set. Re-checking the split files is the next step before claiming a same-set comparison.
Validation: precision 0.9914, recall 0.9950, F1 0.9932, ROC-AUC 0.9996.
Confusion matrix: [[2513, 24], [14, 2782]] — 24 false alarms on 2,537 legit emails (0.95%), vs Logistic Regression 56 on 3,923 legit emails (1.43%) in Week 1.
Note: dataset source bias may inflate scores; cross-dataset test planned. Test set untouched until Week 5.