"""Checkpoint-selection checks shared by runners that early-stop on validation AUPRC."""
import math

# Re-scoring the restored weights in eval mode must reproduce the validation AUPRC recorded
# when that checkpoint was selected. Same weights and same data should agree to float rounding;
# 1e-4 leaves room for non-deterministic GPU reductions (scatter/atomic adds) while still
# catching a wrong or missing state restore.
REPLAY_TOLERANCE = 1e-4


class NoValidCheckpoint(RuntimeError):
    """No epoch produced a finite validation AUPRC, so no checkpoint was selected."""


def require_checkpoint(best_state, best_auc, epochs_executed):
    """Fail the run unless an epoch ran and a checkpoint with a finite validation AUPRC exists."""
    if epochs_executed <= 0:
        raise NoValidCheckpoint('zero epochs were executed')
    if best_state is None or best_auc is None or not math.isfinite(best_auc) or best_auc < 0:
        raise NoValidCheckpoint(
            'no checkpoint selected after {} epoch(s): validation AUPRC was never finite '
            '(best={})'.format(epochs_executed, best_auc))


def verify_replay(restored_auc, best_auc, tol=REPLAY_TOLERANCE):
    """Check the restored checkpoint reproduces its recorded validation AUPRC."""
    if restored_auc is None or not math.isfinite(float(restored_auc)):
        raise NoValidCheckpoint('restored checkpoint has no finite validation AUPRC')
    if abs(float(restored_auc) - float(best_auc)) > tol:
        raise NoValidCheckpoint(
            'restored checkpoint validation AUPRC {:.6f} differs from the selected {:.6f} '
            '(tolerance {:g})'.format(float(restored_auc), float(best_auc), tol))
