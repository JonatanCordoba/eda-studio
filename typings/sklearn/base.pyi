"""Nominal common base for scikit-learn estimators."""

class BaseEstimator:
    """Common base for model and preprocessing components."""
    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return constructor parameters, optionally including nested parameters."""
        ...
