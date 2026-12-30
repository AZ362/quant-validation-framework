"""Strategy-agnostic validation of optimization trials (PBO, DSR, purged walk-forward, plateau, cost stress)."""
from .trial_store import TrialStore, load_trial_store, save_trial_store  # noqa: F401
from .gauntlet import run_validation, DEFAULT_CONFIG  # noqa: F401
