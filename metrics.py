"""Thread-safe performance metrics for the live banking dashboard."""

from __future__ import annotations

import time
from collections import Counter, deque
from threading import Lock
from typing import Any, Deque, Dict, List, Optional


class Metrics:
    """Collect and expose streaming performance statistics."""

    def __init__(self, history_limit: int = 100) -> None:
        self._lock = Lock()
        self.history_limit = history_limit
        self.start_time = time.perf_counter()
        self.total_processed = 0
        self.total_fraud = 0
        self.total_normal = 0
        self.total_latency_ms = 0.0
        self.current_latency_ms = 0.0
        self.risk_score_sum = 0.0
        self.highest_risk_transaction: Optional[Dict[str, Any]] = None
        self.latest_transactions: Deque[Dict[str, Any]] = deque(maxlen=history_limit)
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=25)
        self.fraud_type_counter: Counter[str] = Counter()
        self.bank_counter: Counter[str] = Counter()
        self.location_counter: Counter[str] = Counter()
        self.fraud_trend: List[int] = []

    def update(
        self,
        transaction: Dict[str, Any],
        fraud_result: Dict[str, Any],
        prevention_result: Optional[Dict[str, Any]],
        latency_ms: float,
    ) -> None:
        """Update the live aggregates for a single processed transaction."""

        processed = {
            **transaction,
            **fraud_result,
            **(prevention_result or {}),
            "Processing_Latency_ms": round(latency_ms, 4),
        }

        fraud_label = str(processed.get("Fraud_Label", "Normal"))
        fraud_type = str(processed.get("Fraud_Type") or "Normal")
        risk_score = float(processed.get("Risk_Score", 0.0) or 0.0)
        bank_name = str(processed.get("Bank_Name") or "Unknown")
        location = str(processed.get("Location") or "Unknown")

        with self._lock:
            self.total_processed += 1
            self.current_latency_ms = latency_ms
            self.total_latency_ms += latency_ms
            self.risk_score_sum += risk_score
            self.latest_transactions.appendleft(processed)

            if fraud_label == "Fraud":
                self.total_fraud += 1
                self.alerts.appendleft(processed)
                self.fraud_type_counter[fraud_type] += 1
                self.fraud_trend.append(1)
            else:
                self.total_normal += 1
                self.fraud_trend.append(0)

            self.bank_counter[bank_name] += 1
            self.location_counter[location] += 1

            current_highest = self.highest_risk_transaction
            if current_highest is None:
                self.highest_risk_transaction = processed
            else:
                previous_score = float(current_highest.get("Risk_Score", 0.0) or 0.0)
                if risk_score >= previous_score:
                    self.highest_risk_transaction = processed

            if len(self.fraud_trend) > 500:
                self.fraud_trend = self.fraud_trend[-500:]

    def snapshot(self) -> Dict[str, Any]:
        """Return a dashboard-ready metrics snapshot."""

        with self._lock:
            elapsed = max(time.perf_counter() - self.start_time, 1e-9)
            total_processed = self.total_processed
            fraud_count = self.total_fraud
            average_latency = self.total_latency_ms / total_processed if total_processed else 0.0
            average_risk_score = self.risk_score_sum / total_processed if total_processed else 0.0
            fraud_percentage = (fraud_count / total_processed * 100.0) if total_processed else 0.0
            transactions_per_second = total_processed / elapsed

            return {
                "Total Transactions": total_processed,
                "Transactions Per Second": transactions_per_second,
                "Fraud Count": fraud_count,
                "Normal Count": self.total_normal,
                "Fraud Percentage": fraud_percentage,
                "Average Risk Score": average_risk_score,
                "Average Processing Latency": average_latency,
                "Running Time": elapsed,
                "Performance Statistics": {
                    "Peak TPS": transactions_per_second,
                    "Average Latency": average_latency,
                    "Average Risk Score": average_risk_score,
                    "Fraud Count": fraud_count,
                    "Normal Count": self.total_normal,
                },
                "Latest Transactions": list(self.latest_transactions),
                "Fraud Alerts": list(self.alerts),
                "Highest Risk Transaction": self.highest_risk_transaction,
                "Most Common Fraud Type": self.fraud_type_counter.most_common(1)[0][0] if self.fraud_type_counter else "N/A",
                "Most Targeted Bank": self.bank_counter.most_common(1)[0][0] if self.bank_counter else "N/A",
                "Most Targeted Location": self.location_counter.most_common(1)[0][0] if self.location_counter else "N/A",
                "Fraud Type Distribution": dict(self.fraud_type_counter),
                "Bank Distribution": dict(self.bank_counter),
                "Location Distribution": dict(self.location_counter),
                "Fraud Trend": list(self.fraud_trend),
            }

    def reset(self) -> None:
        """Reset all counters to begin a fresh run."""

        with self._lock:
            self.start_time = time.perf_counter()
            self.total_processed = 0
            self.total_fraud = 0
            self.total_normal = 0
            self.total_latency_ms = 0.0
            self.current_latency_ms = 0.0
            self.risk_score_sum = 0.0
            self.highest_risk_transaction = None
            self.latest_transactions.clear()
            self.alerts.clear()
            self.fraud_type_counter.clear()
            self.bank_counter.clear()
            self.location_counter.clear()
            self.fraud_trend.clear()
