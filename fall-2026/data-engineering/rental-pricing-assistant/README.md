# Rental Pricing Assistant

**Task:** For a rental listing, a night and a price, estimate the probability that the night gets booked within the next seven days, and suggest a price for nights likely to stay empty. The system has to process one daily snapshot at a time, train a model, serve it through an API, track every training run and monitor predictions once their labels are known.

**What I did:** The code follows the data flow, one folder per step in `src/rental/`: cleaning and daily quality checks, 7-day labels checked against reservations, features that only use what was known on each day, a daily pipeline with backfill, PyTorch training, a FastAPI service with batch scoring, MLflow tracking and daily monitoring. The model is built so a higher price can never raise the booking probability. Splits are by time with a 7-day gap and a set of held-out listings, so nothing leaks across days. Every answer is logged with the model version, and each model folder stores the code commit and the SHA-256 of the data, so any logged answer can be replayed to the identical number. All settings are in `configs/base.yaml`.

On the last two weeks of unseen data the model ranked a taken night above an open one 79% of the time (AUC 0.79, vs 0.74 for a lead time and weekday rule), and monitoring flagged the drift a week after demand dropped.

```
uv sync
source env.sh
uv run python -m rental.step4_daily_pipeline.pipeline prepare
uv run python -m rental.step4_daily_pipeline.pipeline backfill
uv run python -m rental.step5_training.train
uv run uvicorn rental.step6_serving.api:app --port 8000
uv run pytest -q
```

The data is proprietary and was licensed for the assignment only, so it is not included. The tests run on small synthetic data in `tests/synthetic.py`.
