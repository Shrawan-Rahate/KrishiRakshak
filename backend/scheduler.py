"""Phase 1 safety interlock. No background provider calls or artifact writes."""


def run_scheduler():
    raise SystemExit("Scheduling disabled. Use python -m backend.ml.train_model for offline training.")


if __name__ == "__main__":
    run_scheduler()
