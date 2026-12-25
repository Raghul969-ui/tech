from __future__ import annotations

from typing import Any


class DecodedLabelModel:
    """Expose a fitted integer-target estimator through its original string labels."""
    def __init__(self, model: Any, label_encoder: Any) -> None:
        self.model = model
        self.label_encoder = label_encoder
        self.classes_ = label_encoder.classes_
        if hasattr(model, "feature_names_in_"):
            self.feature_names_in_ = model.feature_names_in_

    def predict(self, x: Any) -> Any:
        return self.label_encoder.inverse_transform(self.model.predict(x).astype(int))

    def predict_proba(self, x: Any) -> Any:
        return self.model.predict_proba(x)
