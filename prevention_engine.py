"""Real-time fraud prevention, case management, and follow-up simulation."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
import math
from threading import Lock
from typing import Any, Deque, Dict, List, Optional, Set

from config import (
    ACCOUNT_ACTIVITY_LIMIT,
    ALLOW_RISK_THRESHOLD,
    BEHAVIORAL_VERIFY_THRESHOLD,
    CASE_TIMELINE_LIMIT,
    ESCALATION_SUSPICIOUS_COUNT,
    EXPOSURE_PREVENTION_FACTOR,
    HOLD_RISK_THRESHOLD,
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_text(value: Any, default: str = "N/A") -> str:
    text = str(value).strip() if value is not None else ""
    return text if text and text.lower() != "nan" else default


def _parse_datetime(value: Any) -> Optional[datetime]:
    text = _safe_text(value, "")
    if not text:
        return None

    for fmt in (
        "%d-%m-%Y %H.%M",
        "%d-%m-%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _format_currency(value: float) -> str:
    if float(value).is_integer():
        return f"₹{value:,.0f}"
    return f"₹{value:,.2f}"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = math.sin(delta_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    return 2.0 * radius_km * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _stamp() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def _clock() -> str:
    return datetime.utcnow().strftime("%H:%M:%S")


def _current_year_case_prefix() -> str:
    return f"FRD-{datetime.utcnow().year}"


def _amount_spike(amount: float, average_amount: float) -> bool:
    if average_amount <= 0:
        return amount >= 10000.0
    return amount >= (average_amount * 4.0)


def _trend_ratio(current: float, baseline: float) -> float:
    if baseline <= 0:
        return current if current > 0 else 1.0
    return current / baseline


def _top_relevant(items: List[str], limit: int = 5) -> List[str]:
    seen: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
        if len(seen) >= limit:
            break
    return seen


@dataclass(slots=True)
class AccountProfile:
    account_id: str
    current_status: str = "NORMAL"
    risk_score: float = 0.0
    suspicious_transactions: int = 0
    devices: Set[str] = field(default_factory=set)
    locations: Set[str] = field(default_factory=set)
    recent_activity: Deque[str] = field(default_factory=lambda: deque(maxlen=ACCOUNT_ACTIVITY_LIMIT))
    recent_amounts: Deque[float] = field(default_factory=lambda: deque(maxlen=ACCOUNT_ACTIVITY_LIMIT))
    recent_timestamps: Deque[datetime] = field(default_factory=lambda: deque(maxlen=ACCOUNT_ACTIVITY_LIMIT))
    merchants: Set[str] = field(default_factory=set)
    payment_methods: Set[str] = field(default_factory=set)
    recipients: Set[str] = field(default_factory=set)
    transaction_types: Set[str] = field(default_factory=set)
    ip_addresses: Set[str] = field(default_factory=set)
    active_cases: Set[str] = field(default_factory=set)
    total_transactions: int = 0
    last_transaction_time: str = "N/A"
    last_device: str = "N/A"
    last_location: str = "N/A"
    average_amount: float = 0.0
    max_amount: float = 0.0
    min_amount: float = 0.0
    average_gap_minutes: float = 0.0
    average_daily_spending: float = 0.0
    favorite_hour: Optional[int] = None
    first_transaction_time: Optional[datetime] = None
    last_transaction_dt: Optional[datetime] = None
    device_switches: int = 0
    location_switches: int = 0
    merchant_switches: int = 0
    last_merchant: str = "N/A"
    last_ip_address: str = "N/A"

    def _recompute_time_stats(self) -> None:
        if not self.recent_timestamps:
            return

        ordered = sorted(self.recent_timestamps)
        gaps = []
        for previous, current in zip(ordered, ordered[1:]):
            gaps.append((current - previous).total_seconds() / 60.0)
        self.average_gap_minutes = sum(gaps) / len(gaps) if gaps else 0.0

        hourly_counter: Counter[int] = Counter(item.hour for item in ordered)
        if hourly_counter:
            self.favorite_hour = hourly_counter.most_common(1)[0][0]

        span_days = max((ordered[-1] - ordered[0]).total_seconds() / 86400.0, 1.0)
        self.average_daily_spending = sum(self.recent_amounts) / span_days if self.recent_amounts else 0.0

    def transaction_velocity(self, current_time: Optional[datetime]) -> float:
        if current_time is None or self.last_transaction_dt is None:
            return 0.0
        gap_minutes = max((current_time - self.last_transaction_dt).total_seconds() / 60.0, 0.01)
        return 60.0 / gap_minutes

    def build_baseline_snapshot(self) -> Dict[str, Any]:
        return {
            "Avg Amount": round(self.average_amount, 2),
            "Known Devices": len(self.devices),
            "Known Locations": len(self.locations),
            "Known Merchants": len(self.merchants),
            "Known Payment Methods": len(self.payment_methods),
            "Avg Gap Minutes": round(self.average_gap_minutes, 2),
            "Avg Daily Spending": round(self.average_daily_spending, 2),
            "Favorite Hour": self.favorite_hour,
            "Last Device": self.last_device,
            "Last Location": self.last_location,
            "Last Merchant": self.last_merchant,
        }

    def profile_label(self) -> str:
        if len(self.recipients) >= 6:
            return "Potential mule behavior"
        if len(self.merchants) >= 6 and self.average_amount < 10000:
            return "Many small merchant transactions"
        if self.total_transactions <= 4 and self.average_amount > 50000:
            return "Occasional high-value transfers"
        if self.transaction_types and {"Card", "POS"}.intersection(self.transaction_types):
            return "Card-heavy customer"
        if len(self.devices) >= 2 and self.average_amount < 15000:
            return "Frequent UPI user"
        return "Regular retail banking customer"

    def record_transaction(self, transaction_id: str, amount: float, device_id: str, location: str, timestamp: Optional[datetime] = None) -> None:
        self.total_transactions += 1
        self.last_transaction_time = _stamp()
        self.last_device = device_id
        self.last_location = location
        self.devices.add(device_id)
        self.locations.add(location)
        self.recent_amounts.append(amount)
        self.average_amount = sum(self.recent_amounts) / len(self.recent_amounts)
        self.max_amount = max(self.max_amount, amount)
        self.min_amount = amount if self.min_amount == 0.0 else min(self.min_amount, amount)
        if timestamp is not None:
            if self.first_transaction_time is None:
                self.first_transaction_time = timestamp
            self.last_transaction_dt = timestamp
            self.recent_timestamps.append(timestamp)
            self._recompute_time_stats()
        self.recent_activity.appendleft(f"{_clock()} - {transaction_id} - {amount:,.2f}")

    def to_summary(self) -> Dict[str, Any]:
        return {
            "Account ID": self.account_id,
            "Current Status": self.current_status,
            "Risk Score": round(self.risk_score, 2),
            "Suspicious Transactions": self.suspicious_transactions,
            "Devices": len(self.devices),
            "Locations": len(self.locations),
            "Merchants": len(self.merchants),
            "Recipients": len(self.recipients),
            "Recent Activity": list(self.recent_activity),
            "Active Cases": len(self.active_cases),
            "Last Transaction Time": self.last_transaction_time,
            "Last Device": self.last_device,
            "Last Location": self.last_location,
            "Average Amount": round(self.average_amount, 2),
            "Average Daily Spending": round(self.average_daily_spending, 2),
            "Average Gap Minutes": round(self.average_gap_minutes, 2),
            "Behavior Profile": self.profile_label(),
        }


@dataclass(slots=True)
class BehavioralEvidence:
    scenario: str
    headline: str
    action: str
    behavior_change_score: float
    evidence_points: List[str]
    normal_vs_current: List[Dict[str, str]]
    what_happened: str
    why_unusual: str
    what_changed: str
    next_action: str
    timeline: List[str]

    def to_summary(self) -> Dict[str, Any]:
        return {
            "Scenario": self.scenario,
            "Headline": self.headline,
            "Action": self.action,
            "Behavior Change Score": round(self.behavior_change_score, 2),
            "Evidence Points": self.evidence_points,
            "Normal Vs Current": self.normal_vs_current,
            "What Happened": self.what_happened,
            "Why Unusual": self.why_unusual,
            "What Changed": self.what_changed,
            "Recommended Next Action": self.next_action,
            "Behavioral Timeline": self.timeline,
        }


@dataclass(slots=True)
class CaseRecord:
    case_id: str
    transaction_id: str
    account_id: str
    amount: float
    fraud_type: str
    risk_score: float
    detection_reasons: str
    behavioral_evidence: Dict[str, Any]
    created_time: str
    current_status: str
    customer_response: str = "AWAITING VERIFICATION"
    number_subsequent_transactions: int = 0
    number_suspicious_subsequent_transactions: int = 0
    new_devices: int = 0
    new_locations: int = 0
    follow_up_events: int = 0
    last_updated_time: str = field(default_factory=_stamp)
    contact_status: str = "Not Contacted"
    last_contact_time: str = "N/A"
    contact_attempts: int = 0
    timeline: Deque[str] = field(default_factory=lambda: deque(maxlen=CASE_TIMELINE_LIMIT))
    observed_devices: Set[str] = field(default_factory=set, repr=False)
    observed_locations: Set[str] = field(default_factory=set, repr=False)
    observed_merchants: Set[str] = field(default_factory=set, repr=False)
    observed_recipients: Set[str] = field(default_factory=set, repr=False)
    history: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=CASE_TIMELINE_LIMIT), repr=False)

    def add_event(self, message: str) -> None:
        self.timeline.append(f"{_clock()} — {message}")
        self.follow_up_events += 1
        self.last_updated_time = _stamp()

    def add_transaction_event(self, transaction: Dict[str, Any]) -> None:
        self.history.appendleft(
            {
                "Transaction ID": _safe_text(transaction.get("Transaction_ID")),
                "Timestamp": _safe_text(transaction.get("Timestamp")),
                "Amount": _safe_float(transaction.get("Amount")),
                "Location": _safe_text(transaction.get("Location")),
                "Device": _safe_text(transaction.get("Device_ID")),
                "Merchant": _safe_text(transaction.get("Merchant_Name")),
                "Recipient": _safe_text(transaction.get("Receiver_Account")),
                "Type": _safe_text(transaction.get("Transaction_Type")),
            }
        )

    def to_summary(self) -> Dict[str, Any]:
        follow_up_status = self.contact_status
        if self.customer_response == "CUSTOMER VERIFIED":
            follow_up_status = "Verified"
        elif self.customer_response == "VERIFICATION FAILED":
            follow_up_status = "Customer Responded"
        elif self.customer_response == "NO RESPONSE":
            follow_up_status = "No Response"

        display_status = self.current_status
        if self.customer_response == "CUSTOMER VERIFIED" and self.current_status == "RELEASED":
            display_status = "LEGITIMATE ACTIVITY"

        return {
            "Case ID": self.case_id,
            "Transaction ID": self.transaction_id,
            "Account ID": self.account_id,
            "Amount": round(self.amount, 2),
            "Fraud Type": self.fraud_type,
            "Risk Score": round(self.risk_score, 2),
            "Behavior Change Score": self.behavioral_evidence.get("Behavior Change Score", 0.0),
            "Behavior Narrative": self.behavioral_evidence.get("Headline", "N/A"),
            "Detection Reasons": self.detection_reasons,
            "Behavioral Evidence": self.behavioral_evidence,
            "Created Time": self.created_time,
            "Current Status": display_status,
            "Customer Response": self.customer_response,
            "Recommended Next Action": self.behavioral_evidence.get("Recommended Next Action", "N/A"),
            "Number of Subsequent Transactions": self.number_subsequent_transactions,
            "Number of Suspicious Subsequent Transactions": self.number_suspicious_subsequent_transactions,
            "New Devices": self.new_devices,
            "New Locations": self.new_locations,
            "Follow-up Events": self.follow_up_events,
            "Last Updated Time": self.last_updated_time,
            "Contact Status": follow_up_status,
            "Last Contact Time": self.last_contact_time,
            "Contact Attempts": self.contact_attempts,
            "Timeline": list(self.timeline),
            "Case History": list(self.history),
            "Display Status": display_status,
        }


class PreventionEngine:
    """Assign actions, manage active cases, and simulate customer follow-up."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._case_counter = 0
        self._transaction_counter = 0
        self._account_profiles: Dict[str, AccountProfile] = {}
        self._cases: Dict[str, CaseRecord] = {}
        self._case_id_by_transaction_id: Dict[str, str] = {}
        self._decision_cache: Dict[str, Dict[str, Any]] = {}
        self._active_case_ids_by_account: Dict[str, Set[str]] = defaultdict(set)
        self._decision_counter: Counter[str] = Counter()
        self._status_counter: Counter[str] = Counter()
        self._resolved_case_counter = 0
        self._estimated_prevented_exposure = 0.0

    def _next_case_id(self) -> str:
        self._case_counter += 1
        return f"{_current_year_case_prefix()}-{self._case_counter:05d}"

    def _get_profile(self, account_id: str) -> AccountProfile:
        profile = self._account_profiles.get(account_id)
        if profile is None:
            profile = AccountProfile(account_id=account_id)
            self._account_profiles[account_id] = profile
        return profile

    def _update_profile_with_transaction(self, profile: AccountProfile, transaction: Dict[str, Any]) -> None:
        merchant = _safe_text(transaction.get("Merchant_Name"))
        recipient = _safe_text(transaction.get("Receiver_Account"))
        transaction_type = _safe_text(transaction.get("Transaction_Type"))
        ip_address = _safe_text(transaction.get("IP_Address"))
        if merchant != "N/A":
            if profile.merchants and merchant not in profile.merchants:
                profile.merchant_switches += 1
            profile.merchants.add(merchant)
            profile.last_merchant = merchant
        if recipient != "N/A":
            profile.recipients.add(recipient)
        if transaction_type != "N/A":
            profile.transaction_types.add(transaction_type)
        if ip_address != "N/A":
            profile.ip_addresses.add(ip_address)
            profile.last_ip_address = ip_address

    def _infer_scenario(
        self,
        profile: AccountProfile,
        transaction: Dict[str, Any],
        amount: float,
        risk_score: float,
        new_device: bool,
        new_location: bool,
        amount_spike: bool,
        velocity_spike: bool,
        current_time: Optional[datetime],
    ) -> BehavioralEvidence:
        merchant = _safe_text(transaction.get("Merchant_Name"))
        recipient = _safe_text(transaction.get("Receiver_Account"))
        transaction_type = _safe_text(transaction.get("Transaction_Type"))
        ip_address = _safe_text(transaction.get("IP_Address"))
        device_id = _safe_text(transaction.get("Device_ID"))
        location = _safe_text(transaction.get("Location"))
        current_velocity = profile.transaction_velocity(current_time)
        current_hour = current_time.hour if current_time else None

        if profile.total_transactions < 2:
            return BehavioralEvidence(
                scenario="NORMAL ACCOUNT BEHAVIOR",
                headline="Transaction matches the current low-history baseline.",
                action="ALLOW",
                behavior_change_score=0.0,
                evidence_points=[
                    "Insufficient history for a deviation-based alert",
                    f"Amount: {_format_currency(amount)}",
                    f"Location: {_safe_text(transaction.get('Location'))}",
                ],
                normal_vs_current=[
                    {"label": "Avg amount", "baseline": _format_currency(profile.average_amount or amount), "current": _format_currency(amount)},
                    {"label": "Known devices", "baseline": str(len(profile.devices)), "current": str(len(profile.devices) + (1 if device_id not in profile.devices else 0))},
                    {"label": "Known locations", "baseline": str(len(profile.locations)), "current": str(len(profile.locations) + (1 if location not in profile.locations else 0))},
                ],
                what_happened="A routine transaction was observed before enough history existed to compare it against a baseline.",
                why_unusual="No confirmed deviation can be established from the available history.",
                what_changed="The account is still building its behavior profile.",
                next_action="ALLOW",
                timeline=[
                    "Initial activity observed",
                    "Profile is still learning the account baseline",
                ],
            )

        if amount < 1000 and transaction_type.lower() in {"card", "pos"} and len(profile.merchants) >= 3:
            return BehavioralEvidence(
                scenario="CARD TESTING",
                headline="Repeated low-value transactions indicate possible payment-method testing.",
                action="VERIFY / TEMPORARY HOLD",
                behavior_change_score=min(100.0, 30.0 + max(0.0, 100.0 - amount / 25.0)),
                evidence_points=[
                    f"Repeated low-value spend: {_format_currency(amount)}",
                    f"Merchant changed to {merchant}",
                    f"Customer usually spends around {_format_currency(profile.average_amount)}",
                ],
                normal_vs_current=[
                    {"label": "Avg amount", "baseline": _format_currency(profile.average_amount), "current": _format_currency(amount)},
                    {"label": "Known merchants", "baseline": str(len(profile.merchants)), "current": merchant},
                    {"label": "Txn type", "baseline": ", ".join(_top_relevant(list(profile.transaction_types), 2)) or "N/A", "current": transaction_type},
                ],
                what_happened=f"Small {transaction_type.lower()} transaction occurred at {merchant}.",
                why_unusual="Repeated low-value activity and merchant variation do not match the customer's normal spend pattern.",
                what_changed="Merchant mix and payment intensity changed immediately before the transaction.",
                next_action="VERIFY / TEMPORARY HOLD",
                timeline=[
                    "Small card authorizations observed",
                    "Repeated attempts across merchants",
                    "Merchant pattern diverged from the customer's normal history",
                    "Transaction held for payment-method testing review",
                ],
            )

        if new_device and new_location and amount_spike and risk_score >= HOLD_RISK_THRESHOLD:
            normal_vs_current = [
                {"label": "Avg amount", "baseline": _format_currency(profile.average_amount), "current": _format_currency(amount)},
                {"label": "Known devices", "baseline": str(len(profile.devices)), "current": "NEW"},
                {"label": "Usual location", "baseline": ", ".join(_top_relevant(list(profile.locations), 1)) or "N/A", "current": _safe_text(transaction.get("Location"))},
            ]
            if current_hour is not None:
                normal_vs_current.append({"label": "Usual time", "baseline": f"{profile.favorite_hour:02d}:00" if profile.favorite_hour is not None else "N/A", "current": f"{current_hour:02d}:00"})
            return BehavioralEvidence(
                scenario="ACCOUNT TAKEOVER",
                headline="Behavior changed significantly from the customer's established profile.",
                action="TEMPORARY HOLD + CUSTOMER VERIFICATION",
                behavior_change_score=min(100.0, 45.0 + (25.0 if new_device else 0.0) + (20.0 if new_location else 0.0) + (20.0 if amount_spike else 0.0)),
                evidence_points=[
                    "First transaction from this device",
                    "First transaction from this location",
                    f"Amount is {_trend_ratio(amount, profile.average_amount):.1f}x the customer average",
                    "Transaction occurred outside the normal activity window",
                ],
                normal_vs_current=normal_vs_current,
                what_happened=f"A {_format_currency(amount)} transfer was initiated from a new device and location.",
                why_unusual="The account is using an unfamiliar authentication context for a high-value transfer.",
                what_changed="Device, location, and amount all diverged from the customer's normal pattern.",
                next_action="TEMPORARY HOLD + CUSTOMER VERIFICATION",
                timeline=[
                    "Normal activity",
                    "New device detected",
                    "New location detected",
                    "Large transfer initiated",
                    "Transaction held",
                    "Customer verification requested",
                ],
            )

        if new_device and amount_spike and len(profile.devices) >= 1:
            return BehavioralEvidence(
                scenario="IDENTITY THEFT",
                headline="Transaction behavior is inconsistent with the established customer profile.",
                action="HOLD + IDENTITY VERIFICATION",
                behavior_change_score=min(100.0, 35.0 + (20.0 if new_device else 0.0) + (20.0 if new_location else 0.0) + (15.0 if amount_spike else 0.0) + (10.0 if current_velocity > 2 else 0.0)),
                evidence_points=[
                    f"Device changed from {profile.last_device} to {_safe_text(transaction.get('Device_ID'))}",
                    f"Location changed from {profile.last_location} to {_safe_text(transaction.get('Location'))}",
                    f"Amount is {_trend_ratio(amount, profile.average_amount):.1f}x customer average",
                ],
                normal_vs_current=[
                    {"label": "Customer baseline", "baseline": profile.profile_label(), "current": transaction_type},
                    {"label": "Known devices", "baseline": str(len(profile.devices)), "current": "NEW"},
                    {"label": "Average amount", "baseline": _format_currency(profile.average_amount), "current": _format_currency(amount)},
                ],
                what_happened="An otherwise ordinary account suddenly behaved like a different customer.",
                why_unusual="The current event does not fit the account's established device, location, or amount pattern.",
                what_changed="Multiple behavior dimensions diverged at once.",
                next_action="HOLD + IDENTITY VERIFICATION",
                timeline=[
                    "Normal customer profile",
                    "Unusual device",
                    "Unusual location",
                    "Unusual transaction pattern",
                    "Transaction held",
                    "Identity check required",
                ],
            )

        if new_location and current_time is not None and profile.last_transaction_dt is not None:
            elapsed_minutes = max((current_time - profile.last_transaction_dt).total_seconds() / 60.0, 0.1)
            lat1 = _safe_float(transaction.get("Latitude"))
            lon1 = _safe_float(transaction.get("Longitude"))
            lat2 = _safe_float(transaction.get("Prev_Latitude"), lat1)
            lon2 = _safe_float(transaction.get("Prev_Longitude"), lon1)
            distance = _haversine_km(lat1, lon1, lat2, lon2) if lat1 and lon1 and lat2 and lon2 else 0.0
            speed = distance / (elapsed_minutes / 60.0) if elapsed_minutes > 0 else 0.0
            if distance >= 300.0 and speed >= 800.0:
                return BehavioralEvidence(
                    scenario="IMPOSSIBLE TRAVEL",
                    headline="Physical movement is inconsistent with the transaction timeline.",
                    action="VERIFY",
                    behavior_change_score=min(100.0, 40.0 + min(40.0, speed / 40.0) + (20.0 if distance > 500.0 else 0.0)),
                    evidence_points=[
                        f"Distance between observed locations: {distance:,.0f} km",
                        f"Elapsed time: {elapsed_minutes:.0f} minutes",
                        f"Implied travel speed: {speed:,.0f} km/h",
                    ],
                    normal_vs_current=[
                        {"label": "Usual location", "baseline": ", ".join(_top_relevant(list(profile.locations), 1)) or "N/A", "current": _safe_text(transaction.get("Location"))},
                        {"label": "Elapsed time", "baseline": f"{profile.average_gap_minutes:.1f} min" if profile.average_gap_minutes else "N/A", "current": f"{elapsed_minutes:.0f} min"},
                        {"label": "Travel speed", "baseline": "N/A", "current": f"{speed:,.0f} km/h"},
                    ],
                    what_happened="A transaction appeared from a location that should be unreachable in the observed time window.",
                    why_unusual="The movement implied by consecutive transaction locations is physically implausible.",
                    what_changed="Location changed faster than any realistic travel path.",
                    next_action="VERIFY",
                    timeline=[
                        "Transaction at Location A",
                        "Short time interval",
                        f"Transaction at Location B ({distance:,.0f} km away)",
                        "Behavior review requested",
                    ],
                )

        if len(profile.recipients) >= 4 and current_velocity >= 2.5:
            return BehavioralEvidence(
                scenario="MONEY MULE",
                headline="Account behavior resembles rapid fund collection and distribution.",
                action="HOLD + INVESTIGATION",
                behavior_change_score=min(100.0, 35.0 + min(40.0, current_velocity * 8.0) + (10.0 if len(profile.recipients) > 5 else 0.0)),
                evidence_points=[
                    f"Incoming/outgoing recipient count: {len(profile.recipients)}",
                    f"Current velocity is {current_velocity:.1f}x the account's normal pace",
                    f"Transaction type: {transaction_type}",
                ],
                normal_vs_current=[
                    {"label": "Avg daily txns", "baseline": str(max(1, len(profile.recent_amounts) // 2)), "current": str(len(profile.recent_activity))},
                    {"label": "Recipients", "baseline": str(len(profile.recipients)), "current": str(len(profile.recipients))},
                    {"label": "Average gap", "baseline": f"{profile.average_gap_minutes:.1f} min" if profile.average_gap_minutes else "N/A", "current": f"{max(0.0, 60.0 / max(current_velocity, 0.1)):.1f} min"},
                ],
                what_happened="Funds moved through the account rapidly and were then redistributed.",
                why_unusual="The account is collecting and dispersing money much faster than its normal behavior.",
                what_changed="Transaction velocity, recipient count, and flow direction changed sharply.",
                next_action="HOLD + INVESTIGATION",
                timeline=[
                    "Account receives multiple incoming transfers",
                    "Short time interval",
                    "Funds distributed to multiple recipients",
                    "Transaction held",
                    "Additional suspicious recipient detected",
                    "Network investigation",
                ],
            )

        if amount < 1000 and transaction_type.lower() in {"card", "pos"} and len(profile.merchants) >= 2:
            return BehavioralEvidence(
                scenario="CARD TESTING",
                headline="Repeated low-value transactions indicate possible payment-method testing.",
                action="VERIFY / TEMPORARY HOLD",
                behavior_change_score=min(100.0, 30.0 + max(0.0, 100.0 - amount / 25.0)),
                evidence_points=[
                    f"Repeated low-value spend: {_format_currency(amount)}",
                    f"Merchant changed to {merchant}",
                    f"Customer usually spends around {_format_currency(profile.average_amount)}",
                ],
                normal_vs_current=[
                    {"label": "Avg amount", "baseline": _format_currency(profile.average_amount), "current": _format_currency(amount)},
                    {"label": "Known merchants", "baseline": str(len(profile.merchants)), "current": merchant},
                    {"label": "Txn type", "baseline": ", ".join(_top_relevant(list(profile.transaction_types), 2)) or "N/A", "current": transaction_type},
                ],
                what_happened=f"Small {transaction_type.lower()} transaction occurred at {merchant}.",
                why_unusual="Repeated low-value activity and merchant variation do not match the customer's normal spend pattern.",
                what_changed="Merchant mix and payment intensity changed immediately before the transaction.",
                next_action="VERIFY / TEMPORARY HOLD",
                timeline=[
                    "Small card authorizations observed",
                    "Repeated attempts across merchants",
                    "Merchant pattern diverged from the customer's normal history",
                    "Transaction held for payment-method testing review",
                ],
            )

        if new_device and new_location:
            return BehavioralEvidence(
                scenario="NEW IP / DEVICE ANOMALY",
                headline="Authentication context changed immediately before the transaction.",
                action="VERIFY",
                behavior_change_score=min(100.0, 30.0 + (20.0 if new_device else 0.0) + (15.0 if new_location else 0.0) + (15.0 if amount_spike else 0.0) + (10.0 if velocity_spike else 0.0)),
                evidence_points=[
                    f"New device: {_safe_text(transaction.get('Device_ID'))}",
                    f"New IP: {ip_address}",
                    f"Location changed to {_safe_text(transaction.get('Location'))}",
                    f"Amount increased to {_format_currency(amount)}",
                ],
                normal_vs_current=[
                    {"label": "Known devices", "baseline": str(len(profile.devices)), "current": "NEW"},
                    {"label": "Known locations", "baseline": str(len(profile.locations)), "current": _safe_text(transaction.get("Location"))},
                    {"label": "Amount", "baseline": _format_currency(profile.average_amount), "current": _format_currency(amount)},
                ],
                what_happened="A transaction followed a new authentication context.",
                why_unusual="Device and session details do not match the account's normal access pattern.",
                what_changed="The authentication context shifted before the current payment.",
                next_action="VERIFY",
                timeline=[
                    "New device registration",
                    "Password or login activity",
                    "Transaction initiated",
                    "Verification requested",
                ],
            )

        if new_merchant and (amount_spike or new_location or velocity_spike or risk_score >= ALLOW_RISK_THRESHOLD):
            scenario = "SUSPICIOUS MERCHANT"
        else:
            return BehavioralEvidence(
                scenario="NORMAL ACCOUNT BEHAVIOR",
                headline="Transaction stays within the account's observed pattern.",
                action="ALLOW",
                behavior_change_score=0.0,
                evidence_points=[
                    f"Amount: {_format_currency(amount)}",
                    f"Merchant: {merchant}",
                    f"Location: {_safe_text(transaction.get('Location'))}",
                ],
                normal_vs_current=[
                    {"label": "Avg amount", "baseline": _format_currency(profile.average_amount or amount), "current": _format_currency(amount)},
                    {"label": "Known merchants", "baseline": str(len(profile.merchants)), "current": str(len(profile.merchants) + (1 if merchant not in profile.merchants else 0))},
                    {"label": "Avg gap", "baseline": f"{profile.average_gap_minutes:.1f} min" if profile.average_gap_minutes else "N/A", "current": f"{current_velocity:.1f}x pace" if current_velocity else "N/A"},
                ],
                what_happened="The transaction fits the current observed behavior.",
                why_unusual="No material deviation is present in the available history.",
                what_changed="Nothing material changed from the account pattern.",
                next_action="ALLOW",
                timeline=["Normal activity", "No meaningful deviation detected"],
            )

        normal_merchants = ", ".join(_top_relevant(list(profile.merchants), 3)) or "N/A"
        current_merchant = merchant if merchant != "N/A" else "Unfamiliar merchant"
        return BehavioralEvidence(
            scenario=scenario,
            headline="Transaction occurred at an unfamiliar merchant with unusual amount/category.",
            action="VERIFY",
            behavior_change_score=min(100.0, 20.0 + (15.0 if merchant not in profile.merchants else 0.0) + (15.0 if amount_spike else 0.0) + (10.0 if new_location else 0.0) + min(20.0, risk_score / 5.0)),
            evidence_points=[
                f"Normal merchants: {normal_merchants}",
                f"Current merchant: {current_merchant}",
                f"Transaction amount: {_format_currency(amount)}",
            ],
            normal_vs_current=[
                {"label": "Normal merchants", "baseline": normal_merchants, "current": current_merchant},
                {"label": "Avg amount", "baseline": _format_currency(profile.average_amount), "current": _format_currency(amount)},
                {"label": "Avg gap", "baseline": f"{profile.average_gap_minutes:.1f} min" if profile.average_gap_minutes else "N/A", "current": f"{current_velocity:.1f}x pace" if current_velocity else "N/A"},
            ],
            what_happened=f"A {transaction_type.lower()} transaction occurred at {current_merchant}.",
            why_unusual="The merchant and spend category do not match the customer's usual history.",
            what_changed="Merchant choice and amount pattern diverged from the account baseline.",
            next_action="VERIFY",
            timeline=[
                "Normal merchant history",
                "New or unusual merchant observed",
                "Amount/category deviation detected",
                "Verification requested",
            ],
        )

    def _build_case_timeline(self, scenario: str, evidence: BehavioralEvidence, existing_case: Optional[CaseRecord]) -> List[str]:
        history = list(existing_case.timeline)[-4:] if existing_case is not None and existing_case.timeline else []
        timeline = history + evidence.timeline
        if scenario == "ACCOUNT TAKEOVER":
            timeline.extend(["No customer response", "Additional transfer attempt", "Case escalated"])
        elif scenario == "MONEY MULE":
            timeline.extend(["Additional suspicious recipient detected", "Network investigation"])
        elif scenario == "LEGITIMATE CUSTOMER":
            timeline.extend(["Verification requested", "Customer verified", "Transaction released", "Monitoring normal"])
        return timeline[-CASE_TIMELINE_LIMIT:]

    def _create_case(
        self,
        transaction: Dict[str, Any],
        fraud_result: Dict[str, Any],
        current_status: str,
        contact_status: str,
        behavioral_evidence: BehavioralEvidence,
    ) -> CaseRecord:
        transaction_id = _safe_text(transaction.get("Transaction_ID"))
        existing_case_id = self._case_id_by_transaction_id.get(transaction_id)
        if existing_case_id is not None:
            existing_case = self._cases.get(existing_case_id)
            if existing_case is not None:
                return existing_case

        case_id = self._next_case_id()
        case = CaseRecord(
            case_id=case_id,
            transaction_id=transaction_id,
            account_id=_safe_text(transaction.get("Sender_Account")),
            amount=_safe_float(transaction.get("Amount")),
            fraud_type=_safe_text(fraud_result.get("Fraud_Type"), "Normal"),
            risk_score=_safe_float(fraud_result.get("Risk_Score")),
            detection_reasons=_safe_text(fraud_result.get("Detection_Reason"), "No detection reason provided"),
            behavioral_evidence=behavioral_evidence.to_summary(),
            created_time=_stamp(),
            current_status=current_status,
            customer_response="AWAITING VERIFICATION",
            contact_status=contact_status,
            last_contact_time=_stamp(),
            contact_attempts=1,
        )
        device_id = _safe_text(transaction.get("Device_ID"))
        location = _safe_text(transaction.get("Location"))
        merchant = _safe_text(transaction.get("Merchant_Name"))
        recipient = _safe_text(transaction.get("Receiver_Account"))
        case.observed_devices.add(device_id)
        case.observed_locations.add(location)
        case.observed_merchants.add(merchant)
        case.observed_recipients.add(recipient)
        case.add_transaction_event(transaction)
        for event in behavioral_evidence.timeline[:3]:
            case.add_event(event)
        case.add_event(behavioral_evidence.headline)
        case.add_event(f"Recommended next action: {behavioral_evidence.next_action}")
        self._cases[case_id] = case
        self._case_id_by_transaction_id[transaction_id] = case_id
        self._active_case_ids_by_account[case.account_id].add(case_id)
        return case

    def _update_account_status(self, profile: AccountProfile, has_recent_suspicion: bool) -> None:
        active_case_ids = [case_id for case_id in profile.active_cases if case_id in self._cases]
        open_cases = [self._cases[case_id] for case_id in active_case_ids if self._cases[case_id].current_status not in {"RELEASED", "CLOSED"}]

        if any(case.current_status == "FRAUD CONFIRMED" for case in open_cases):
            profile.current_status = "ESCALATED"
        elif any(case.current_status in {"ESCALATED", "UNDER INVESTIGATION"} for case in open_cases):
            profile.current_status = "UNDER INVESTIGATION"
        elif has_recent_suspicion or open_cases or profile.suspicious_transactions > 0:
            profile.current_status = "MONITORED"
        else:
            profile.current_status = "NORMAL"

    def _register_case_follow_up(
        self,
        case: CaseRecord,
        transaction: Dict[str, Any],
        fraud_result: Dict[str, Any],
        amount_spike: bool,
        new_device: bool,
        new_location: bool,
    ) -> None:
        transaction_id = _safe_text(transaction.get("Transaction_ID"))
        if transaction_id == case.transaction_id:
            return

        case.number_subsequent_transactions += 1
        case.add_transaction_event(transaction)
        suspicious_follow_up = bool(
            amount_spike
            or new_device
            or new_location
            or _safe_float(fraud_result.get("Risk_Score")) >= BEHAVIORAL_VERIFY_THRESHOLD
            or _safe_text(fraud_result.get("Fraud_Label")) == "Fraud"
        )

        if new_device and _safe_text(transaction.get("Device_ID")) not in case.observed_devices:
            case.new_devices += 1
            case.observed_devices.add(_safe_text(transaction.get("Device_ID")))
            case.add_event("New device detected")

        if new_location and _safe_text(transaction.get("Location")) not in case.observed_locations:
            case.new_locations += 1
            case.observed_locations.add(_safe_text(transaction.get("Location")))
            case.add_event("New location detected")

        if suspicious_follow_up:
            case.number_suspicious_subsequent_transactions += 1
            case.add_event("Additional suspicious transaction")
        else:
            case.add_event("Follow-up transaction observed")

        if case.customer_response == "NO RESPONSE" and case.number_suspicious_subsequent_transactions >= 2:
            case.current_status = "ESCALATED"
            case.add_event("Case escalated after no response")
        elif case.customer_response == "VERIFICATION FAILED":
            case.current_status = "ESCALATED"
            case.add_event("Case escalated after failed verification")
        elif case.number_suspicious_subsequent_transactions >= ESCALATION_SUSPICIOUS_COUNT:
            case.current_status = "FRAUD CONFIRMED"
            case.add_event("Fraud confirmed from repeated suspicious activity")
        elif case.current_status == "AWAITING VERIFICATION" and case.number_suspicious_subsequent_transactions >= 1:
            case.current_status = "ESCALATED"
            case.add_event("Case escalated while awaiting verification")

        if case.customer_response == "CUSTOMER VERIFIED" and suspicious_follow_up:
            case.current_status = "UNDER INVESTIGATION"
            case.add_event("New suspicious activity detected after verification")
            case.add_event("Monitoring reopened")

    def process_transaction(self, transaction: Dict[str, Any], fraud_result: Dict[str, Any]) -> Dict[str, Any]:
        """Assign a prevention decision and update live monitoring state."""

        account_id = _safe_text(transaction.get("Sender_Account"))
        transaction_id = _safe_text(transaction.get("Transaction_ID"))
        amount = _safe_float(transaction.get("Amount"))
        risk_score = _safe_float(fraud_result.get("Risk_Score"))
        fraud_label = _safe_text(fraud_result.get("Fraud_Label"), "Normal")
        fraud_type = _safe_text(fraud_result.get("Fraud_Type"), "Normal")
        detection_reasons = _safe_text(fraud_result.get("Detection_Reason"), "No detection reason provided")
        device_id = _safe_text(transaction.get("Device_ID"))
        location = _safe_text(transaction.get("Location"))
        average_amount = _safe_float(transaction.get("Average_Transaction"))
        merchant = _safe_text(transaction.get("Merchant_Name"))
        recipient = _safe_text(transaction.get("Receiver_Account"))
        current_time = _parse_datetime(transaction.get("Timestamp"))

        with self._lock:
            cached = self._decision_cache.get(transaction_id)
            if cached is not None:
                return dict(cached)

            self._transaction_counter += 1
            profile = self._get_profile(account_id)
            prior_transactions = profile.total_transactions

            new_device = prior_transactions > 0 and device_id not in profile.devices
            new_location = prior_transactions > 0 and location not in profile.locations
            new_merchant = prior_transactions > 0 and merchant not in profile.merchants
            new_recipient = prior_transactions > 0 and recipient not in profile.recipients
            amount_reference = average_amount if average_amount > 0 else profile.average_amount
            amount_spike = prior_transactions > 1 and _amount_spike(amount, amount_reference)
            velocity_spike = profile.transaction_velocity(current_time) >= 3.0 if current_time is not None else False

            behaviour_score = 0.0
            if prior_transactions > 0 and new_device:
                behaviour_score += 7.5
            if prior_transactions > 0 and new_location:
                behaviour_score += 7.5
            if prior_transactions > 0 and new_merchant:
                behaviour_score += 5.0
            if prior_transactions > 0 and new_recipient:
                behaviour_score += 5.0
            if amount_spike:
                behaviour_score += 10.0
            if velocity_spike:
                behaviour_score += 10.0
            if prior_transactions > 1 and profile.suspicious_transactions >= 1:
                behaviour_score += 5.0
            if prior_transactions > 1 and profile.current_status in {"MONITORED", "UNDER INVESTIGATION", "ESCALATED"}:
                behaviour_score += 5.0

            behavioral_evidence = self._infer_scenario(
                profile=profile,
                transaction=transaction,
                amount=amount,
                risk_score=risk_score,
                new_device=new_device,
                new_location=new_location,
                amount_spike=amount_spike,
                velocity_spike=velocity_spike,
                current_time=current_time,
            )

            behaviour_score = max(behaviour_score, behavioral_evidence.behavior_change_score)

            if risk_score >= HOLD_RISK_THRESHOLD or (fraud_label == "Fraud" and behaviour_score >= HOLD_RISK_THRESHOLD):
                action = "HOLD"
                transaction_status = "TRANSACTION HELD"
                verification_status = "AWAITING VERIFICATION"
                case_status = "UNDER INVESTIGATION"
            elif fraud_label == "Fraud" or risk_score >= ALLOW_RISK_THRESHOLD or behaviour_score >= BEHAVIORAL_VERIFY_THRESHOLD:
                action = "VERIFY"
                transaction_status = "TRANSACTION VERIFICATION REQUIRED"
                verification_status = "AWAITING VERIFICATION"
                case_status = "AWAITING VERIFICATION"
            else:
                action = "ALLOW"
                transaction_status = "APPROVED"
                verification_status = "NOT REQUIRED"
                case_status = "NO CASE"

            self._update_profile_with_transaction(profile, transaction)
            profile.record_transaction(transaction_id, amount, device_id, location, current_time)
            profile.risk_score = risk_score

            if action in {"VERIFY", "HOLD"} or fraud_label == "Fraud":
                profile.suspicious_transactions += 1

            active_case_ids = list(self._active_case_ids_by_account.get(account_id, set()))
            for case_id in active_case_ids:
                case = self._cases.get(case_id)
                if case is None:
                    continue
                if case.current_status in {"RELEASED", "CLOSED"}:
                    continue
                self._register_case_follow_up(case, transaction, fraud_result, amount_spike, new_device, new_location)

            case = None
            if action == "HOLD":
                case = self._create_case(
                    transaction=transaction,
                    fraud_result=fraud_result,
                    current_status=case_status,
                    contact_status="Contact Attempted",
                    behavioral_evidence=behavioral_evidence,
                )
                profile.active_cases.add(case.case_id)
                case.add_event(f"Behavior change score: {behavioral_evidence.behavior_change_score:.2f}")
                self._decision_counter[action] += 1
                self._status_counter[case_status] += 1
                self._estimated_prevented_exposure += amount * min(max(risk_score, 0.0), 100.0) * EXPOSURE_PREVENTION_FACTOR / 100.0
            else:
                self._decision_counter[action] += 1

            self._update_account_status(profile, has_recent_suspicion=action != "ALLOW" or profile.suspicious_transactions > 0)

            if case is None:
                active_case = next((self._cases[cid] for cid in profile.active_cases if cid in self._cases and self._cases[cid].current_status not in {"RELEASED", "CLOSED"}), None)
                case_id = active_case.case_id if active_case is not None else ""
                case_status = active_case.current_status if active_case is not None else "NO CASE"
                customer_response = active_case.customer_response if active_case is not None else "N/A"
                contact_status = active_case.contact_status if active_case is not None else "Not Contacted"
                last_contact_time = active_case.last_contact_time if active_case is not None else "N/A"
                contact_attempts = active_case.contact_attempts if active_case is not None else 0
                timeline = list(active_case.timeline) if active_case is not None else []
                behavioral_snapshot = active_case.behavioral_evidence if active_case is not None else behavioral_evidence.to_summary()
            else:
                case_id = case.case_id
                customer_response = case.customer_response
                contact_status = case.contact_status
                last_contact_time = case.last_contact_time
                contact_attempts = case.contact_attempts
                timeline = list(case.timeline)
                behavioral_snapshot = case.behavioral_evidence

            monitoring_status = profile.current_status
            if action == "ALLOW" and profile.current_status in {"MONITORED", "UNDER INVESTIGATION"}:
                transaction_status = "APPROVED"
                verification_status = "CONTINUED BEHAVIORAL MONITORING"

            result = {
                "Action": action,
                "Status": transaction_status,
                "Verification_Status": verification_status,
                "Case_ID": case_id,
                "Case_Status": case_status,
                "Customer_Response": customer_response,
                "Follow_Up_Status": contact_status,
                "Last_Contact_Time": last_contact_time,
                "Contact_Attempts": contact_attempts,
                "Monitoring_Status": monitoring_status,
                "Timeline": timeline,
                "Behavioral_Evidence": behavioral_snapshot,
                "Behavior_Change_Score": round(behavioral_evidence.behavior_change_score, 2),
                "Behavior_Narrative": behavioral_evidence.headline,
                "Recommended_Next_Action": behavioral_evidence.next_action,
                "Decision_Reason": detection_reasons,
                "Fraud_Follow_Up": "Allowed — Continued Behavioral Monitoring" if action == "ALLOW" and monitoring_status != "NORMAL" else "Allowed" if action == "ALLOW" else "Enabled",
            }

            self._decision_cache[transaction_id] = dict(result)
            return result

    def respond_to_case(self, case_id: str, response: str) -> Optional[Dict[str, Any]]:
        response_normalized = _safe_text(response, "").upper()
        if response_normalized not in {"CUSTOMER VERIFIED", "VERIFICATION FAILED", "NO RESPONSE"}:
            return None

        with self._lock:
            case = self._cases.get(case_id)
            if case is None:
                return None

            case.contact_attempts += 1
            case.last_contact_time = _stamp()
            case.follow_up_events += 1
            case.customer_response = response_normalized
            case.contact_status = {
                "CUSTOMER VERIFIED": "Verified",
                "VERIFICATION FAILED": "Customer Responded",
                "NO RESPONSE": "No Response",
            }[response_normalized]

            if response_normalized == "CUSTOMER VERIFIED":
                case.current_status = "RELEASED"
                case.add_event("Customer verified the transaction")
                case.add_event("Transaction released")
                self._resolved_case_counter += 1
            elif response_normalized == "VERIFICATION FAILED":
                case.current_status = "ESCALATED"
                case.add_event("Verification failed by customer")
                case.add_event("Case escalated")
                self._status_counter["ESCALATED"] += 1
            else:
                case.current_status = "AWAITING VERIFICATION"
                case.add_event("No response received")
                if case.number_suspicious_subsequent_transactions >= ESCALATION_SUSPICIOUS_COUNT:
                    case.current_status = "ESCALATED"
                    case.add_event("Case escalated after repeated no response")
                    self._status_counter["ESCALATED"] += 1

            profile = self._account_profiles.get(case.account_id)
            if profile is not None:
                profile.current_status = "MONITORED" if case.current_status == "RELEASED" else "UNDER INVESTIGATION"
                if case.current_status == "RELEASED" and not any(
                    self._cases[cid].current_status not in {"RELEASED", "CLOSED"} for cid in profile.active_cases if cid in self._cases
                ):
                    profile.current_status = "NORMAL"

            if case.current_status in {"RELEASED", "CLOSED"}:
                self._active_case_ids_by_account[case.account_id].discard(case.case_id)
                if profile is not None:
                    profile.active_cases.discard(case.case_id)

            return case.to_summary()

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            case = self._cases.get(case_id)
            return case.to_summary() if case is not None else None

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            active_cases = [
                case.to_summary()
                for case in sorted(
                    self._cases.values(),
                    key=lambda item: (item.risk_score, item.last_updated_time),
                    reverse=True,
                )
                if case.current_status not in {"RELEASED", "CLOSED"}
            ]
            resolved_cases = [
                case.to_summary()
                for case in sorted(
                    self._cases.values(),
                    key=lambda item: (item.last_updated_time, item.risk_score),
                    reverse=True,
                )
                if case.current_status in {"RELEASED", "CLOSED"}
            ]
            account_rows = [profile.to_summary() for profile in sorted(self._account_profiles.values(), key=lambda item: (item.current_status, item.suspicious_transactions, item.risk_score), reverse=True)]

            accounts_under_monitoring = sum(1 for profile in self._account_profiles.values() if profile.current_status != "NORMAL" or profile.active_cases)
            fraud_confirmed = sum(1 for case in self._cases.values() if case.current_status == "FRAUD CONFIRMED")

            return {
                "Transactions Processed": self._transaction_counter,
                "Transactions Allowed": self._decision_counter.get("ALLOW", 0),
                "Transactions Requiring Verification": self._decision_counter.get("VERIFY", 0),
                "Transactions Held": self._decision_counter.get("HOLD", 0),
                "Fraud Cases Created": len(self._cases),
                "Cases Verified as Legitimate": self._resolved_case_counter,
                "Cases Escalated": self._status_counter.get("ESCALATED", 0),
                "Fraud Confirmed": fraud_confirmed,
                "Accounts Under Monitoring": accounts_under_monitoring,
                "Estimated Potential Exposure Prevented": round(self._estimated_prevented_exposure, 2),
                "Active Fraud Cases": active_cases,
                "Resolved Fraud Cases": resolved_cases,
                "Account Monitoring": account_rows,
            }