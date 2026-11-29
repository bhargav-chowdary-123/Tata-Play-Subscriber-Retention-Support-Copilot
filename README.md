# Tata Play Subscriber Retention & Support Copilot

An AI-powered retention copilot for a DTH/OTT subscriber base. It cleans raw
subscriber and recharge exports, predicts who is likely to churn, segments the
base, estimates revenue at risk, and uses a retrieval-augmented language model
to write a policy-grounded retention brief for the highest-priority subscribers.

## Pipeline

| Stage | Script | What it does | Main outputs |
|---|---|---|---|
| A | `part_a.py` | Audits and cleans raw data, loads SQLite, runs four SQL analyses | `data/clean/*.csv`, `data/tataplay.db` |
| B | `part_b.py` | Leakage-safe churn model, tuning, cost-based threshold | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | `part_c.py` | K-means segments, spend regression, revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | `part_d.py` | Ticket classification, structured extraction, policy RAG | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv` |
| Copilot | `copilot.py` | Validated retention brief per priority subscriber | `outputs/retention_briefs.jsonl` |

Shared code: `features.py` (feature engineering used by Part B and the copilot)
and `llm_client.py` (chat client with retry on HTTP 429).

## Setup

```bash
pip install -r requirements.txt
```

Place these inputs in the project folder (they are not committed):

- `data/raw/`: `subscribers.csv`, `recharges.csv`, `plans.csv`, `tickets.csv`,
  `few_shot_examples.csv`, `policy_eval.csv`
- `data/policies/`: the policy `.txt` files, including `retention_offers_policy.txt`
- `mock_llm.py`: the offline mock chat-completion API

## Run

```bash
python run_all.py          # checks setup, then runs every stage in order
```

Or run the stages one by one, in this order (each uses the previous outputs):

```bash
python part_a.py && python part_b.py && python part_c.py && python part_d.py && python copilot.py
```

Run the tests with `pip install pytest` then `pytest`.

## Key design decisions

- **No leakage.** `next_cycle_recharge_inr` and `closure_request_logged` are
  excluded from the churn model. Part B runs an experiment comparing a model
  with and without them.
- **Preprocessing inside pipelines.** Imputers, scalers and encoders are fitted
  on training data only.
- **Three-way split.** Train, validation and test. Thresholds and the final
  model choice use validation cost; the test set is used only for reporting.
- **Business-cost threshold.** A missed churner costs INR 1,200 and a needless
  offer costs INR 300, so the threshold minimises cost, not accuracy.
- **Date discipline.** Recharge features use only records before 2026-04-01,
  with 2026-03-31 as the snapshot date for recency.
- **Revenue at risk** = churn probability x predicted next recharge. The spend
  model is trained only on stayers who are not in the churn test set.
- **Grounded generation.** The copilot retrieves policy chunks, asks the model
  for one JSON object, validates it with Pydantic (with one retry), and asserts
  that the risk band and policy source match the facts.
- **Risk bands** in `copilot.py` are High at probability 0.40 or above, Medium
  at 0.20 or above, otherwise Low.
- **K = 4 segments** (`CHOSEN_K` in `part_c.py`); the silhouette-best K from
  the sweep is printed alongside for comparison.

## Results

Fill these in from your own run output:

| Item | Value |
|---|---|
| Selected churn model and threshold | |
| Test-set cost vs. no-action and offer-everybody | |
| Top predictive features | |
| Segments and churn rate per segment | |
| Retrieval top-3 hits / keyword baseline | |

## Limitations

- Feature names ending in `_6m` assume the recharge export covers about six
  months; no explicit window filter is applied.
- Clustering uses all subscribers, including those later held out for testing.
- The language model is an offline mock by default; set `LLM_MODE=live`,
  `LLM_URL` and `LLM_API_KEY` to call a real endpoint.

## License

See `LICENSE`.

