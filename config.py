"""Application configuration for the banking fraud analytics demo."""

from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "transactions_with_fraud(1).csv"

APP_TITLE = "Real-Time Online Banking Fraud Analytics System"
APP_SUBTITLE = "Live transaction monitoring, fraud triage, and performance analytics"

TARGET_TPS = 25000
MAX_QUEUE_SIZE = 5000
DASHBOARD_REFRESH_SECONDS = 0.25
TABLE_HISTORY_LIMIT = 100
ALERT_HISTORY_LIMIT = 25
CHART_WINDOW_SIZE = 500
PREVENTION_CASE_CARD_LIMIT = 6
ALLOW_RISK_THRESHOLD = 35.0
HOLD_RISK_THRESHOLD = 75.0
BEHAVIORAL_VERIFY_THRESHOLD = 15.0
ESCALATION_SUSPICIOUS_COUNT = 3
CASE_TIMELINE_LIMIT = 12
ACCOUNT_ACTIVITY_LIMIT = 8
EXPOSURE_PREVENTION_FACTOR = 0.65

BANKING_THEME = {
	"primary": "#0B3A6E",
	"primary_light": "#1D5AA6",
	"background": "#F5F9FF",
	"surface": "#FFFFFF",
	"border": "#D7E2F0",
	"text": "#10243E",
	"muted": "#5B6B7F",
	"success": "#138A36",
	"warning": "#D97706",
	"critical": "#B42318",
	"fraud": "#B42318",
	"normal": "#12805C",
}
