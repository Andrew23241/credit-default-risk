# Credit Default Risk

A reproducible, leak-free benchmark repository for Home Credit Default Risk.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place Kaggle inputs in `data/raw/`:

- `application_train.csv`, `bureau.csv`, `bureau_balance.csv`
- `previous_application.csv`, `POS_CASH_balance.csv`
- `installments_payments.csv`, `credit_card_balance.csv`

Optional external data can be placed in `data/external/` as
`world_bank.csv`, `occupational.csv`, and `cost_of_living.csv`.
The pipeline otherwise creates clearly labeled deterministic fallback benchmarks.

## Run

```bash
python -m src.run_experiments --sample-frac 0.05
python -m src.run_experiments --sample-frac 1.0
python -m src.visualize
streamlit run app/demo_app.py
```

When raw data are absent, `run_experiments` generates a schema-matched
synthetic dataset and executes the configured smoke benchmark. Full benchmark
output is written below `results/`.