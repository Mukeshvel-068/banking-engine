"""Fraud detection engine with a stable interface for future ML replacement."""

from __future__ import annotations

from typing import Any, Dict


class FraudDetector:
    """Detect fraud using labels already present in the dataset."""

    def detect(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
        """Return the fraud assessment for a single live transaction."""

        fraud_label = transaction.get("Fraud_Label", 0)
        fraud_type = transaction.get("Fraud_Type") or "Normal"
        risk_score = transaction.get("Risk_Score", 0)
        detection_reason = transaction.get("Detection_Reason") or "Dataset label available"

        is_fraud = str(fraud_label).strip() in {"1", "Fraud", "True", "true"}

        normalized_label = "Fraud" if is_fraud else "Normal"
        normalized_type = fraud_type if is_fraud and fraud_type not in {None, "", "nan"} else "Normal"

        try:
            normalized_risk = float(risk_score)
        except (TypeError, ValueError):
            normalized_risk = 0.0

        return {
            "Fraud_Label": normalized_label,
            "Fraud_Type": normalized_type,
            "Risk_Score": normalized_risk,
            "Detection_Reason": detection_reason,
        }
