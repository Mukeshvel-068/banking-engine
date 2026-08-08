"""Streamlit entry point for the real-time banking fraud analytics system."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from config import (
    ALERT_HISTORY_LIMIT,
    APP_SUBTITLE,
    APP_TITLE,
    BANKING_THEME,
    CHART_WINDOW_SIZE,
    DASHBOARD_REFRESH_SECONDS,
    DATASET_PATH,
    PREVENTION_CASE_CARD_LIMIT,
    MAX_QUEUE_SIZE,
    TABLE_HISTORY_LIMIT,
    TARGET_TPS,
)
from fraud_detector import FraudDetector
from metrics import Metrics
from prevention_engine import PreventionEngine
from stream_engine import TransactionStreamer

def _format_number(value: float, decimals: int = 2) -> str:
    return f"{value:,.{decimals}f}"


def _style_transaction_table(frame: pd.DataFrame) -> pd.io.formats.style.Styler:
    def highlight(row: pd.Series) -> List[str]:
        action = str(row.get("Action", "ALLOW")).upper()
        status = str(row.get("Status", "")).upper()
        monitoring_status = str(row.get("Monitoring_Status", "")).upper()
        if action == "HOLD" or "HELD" in status:
            color = "background-color: #FFF1F1; color: #7A0F0F; font-weight: 600;"
        elif action == "VERIFY" or "VERIFY" in status:
            color = "background-color: #FFF8E1; color: #7A4B00; font-weight: 600;"
        elif action == "ALLOW" and monitoring_status != "NORMAL":
            color = "background-color: #EEF7FF; color: #0B3A6E; font-weight: 600;"
        else:
            color = ""
        return [color] * len(row)

    return frame.style.apply(highlight, axis=1)


def _choose_status(metrics_snapshot: Dict[str, Any]) -> str:
    fraud_percentage = metrics_snapshot["Fraud Percentage"]
    tps = metrics_snapshot["Transactions Per Second"]
    if fraud_percentage >= 15 or tps < 1:
        return "Critical"
    if fraud_percentage >= 5:
        return "Warning"
    return "Normal"


def _produce_transactions(streamer: TransactionStreamer, input_queue: queue.Queue, stop_event: threading.Event) -> None:
    try:
        for transaction in streamer.stream():
            if stop_event.is_set():
                break
            while not stop_event.is_set():
                try:
                    input_queue.put(transaction, timeout=0.05)
                    break
                except queue.Full:
                    continue
        input_queue.put(None)
    except Exception as exc:
        input_queue.put({"__error__": str(exc)})


def _consume_transactions(
    input_queue: queue.Queue,
    output_queue: queue.Queue,
    metrics: Metrics,
    detector: FraudDetector,
    prevention_engine: PreventionEngine,
    stop_event: threading.Event,
) -> None:
    try:
        while not stop_event.is_set():
            try:
                transaction = input_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            if transaction is None:
                output_queue.put(None)
                break

            if isinstance(transaction, dict) and transaction.get("__error__"):
                raise RuntimeError(transaction["__error__"])

            start = time.perf_counter()
            fraud_result = detector.detect(transaction)
            prevention_result = prevention_engine.process_transaction(transaction, fraud_result)
            latency_ms = (time.perf_counter() - start) * 1000.0
            metrics.update(transaction, fraud_result, prevention_result, latency_ms)
            output_queue.put({**transaction, **fraud_result, **prevention_result, "Processing_Latency_ms": round(latency_ms, 4)})
    except Exception as exc:
        output_queue.put({"__error__": str(exc)})


def _transaction_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(
            columns=[
                "Timestamp",
                "Transaction_ID",
                "Sender_Account",
                "Receiver_Account",
                "Amount",
                "Bank_Name",
                "Location",
                "Device_ID",
                "Fraud_Label",
                "Fraud_Type",
                "Risk_Score",
                "Action",
                "Status",
                "Case_ID",
                "Case_Status",
                "Monitoring_Status",
            ]
        )

    frame = pd.DataFrame(records)
    columns = [
        "Timestamp",
        "Transaction_ID",
        "Sender_Account",
        "Receiver_Account",
        "Amount",
        "Bank_Name",
        "Location",
        "Device_ID",
        "Fraud_Label",
        "Fraud_Type",
        "Risk_Score",
        "Action",
        "Status",
        "Case_ID",
        "Case_Status",
        "Monitoring_Status",
    ]
    present_columns = [column for column in columns if column in frame.columns]
    frame = frame.loc[:, present_columns].copy()
    if "Amount" in frame.columns:
        frame["Amount"] = pd.to_numeric(frame["Amount"], errors="coerce").fillna(0.0).map(lambda value: f"{value:,.2f}")
    if "Risk_Score" in frame.columns:
        frame["Risk_Score"] = pd.to_numeric(frame["Risk_Score"], errors="coerce").fillna(0.0).map(lambda value: f"{value:.2f}")
    return frame


def _case_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()

    frame = pd.DataFrame(records)
    columns = [
        "Case ID",
        "Transaction ID",
        "Account ID",
        "Amount",
        "Fraud Type",
        "Risk Score",
        "Behavior Change Score",
        "Behavior Narrative",
        "Detection Reasons",
        "Created Time",
        "Current Status",
        "Customer Response",
        "Recommended Next Action",
        "Number of Subsequent Transactions",
        "Number of Suspicious Subsequent Transactions",
        "New Devices",
        "New Locations",
        "Follow-up Events",
        "Contact Status",
        "Last Contact Time",
        "Contact Attempts",
    ]
    present_columns = [column for column in columns if column in frame.columns]
    frame = frame.loc[:, present_columns].copy()
    if "Amount" in frame.columns:
        frame["Amount"] = pd.to_numeric(frame["Amount"], errors="coerce").fillna(0.0).map(lambda value: f"{value:,.2f}")
    if "Risk Score" in frame.columns:
        frame["Risk Score"] = pd.to_numeric(frame["Risk Score"], errors="coerce").fillna(0.0).map(lambda value: f"{value:.2f}")
    if "Behavior Change Score" in frame.columns:
        frame["Behavior Change Score"] = pd.to_numeric(frame["Behavior Change Score"], errors="coerce").fillna(0.0).map(lambda value: f"{value:.2f}")
    return frame


def _account_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()

    frame = pd.DataFrame(records)
    columns = [
        "Account ID",
        "Current Status",
        "Risk Score",
        "Suspicious Transactions",
        "Devices",
        "Locations",
        "Merchants",
        "Recipients",
        "Average Amount",
        "Average Daily Spending",
        "Average Gap Minutes",
        "Behavior Profile",
        "Recent Activity",
        "Active Cases",
        "Last Transaction Time",
        "Last Device",
        "Last Location",
    ]
    present_columns = [column for column in columns if column in frame.columns]
    frame = frame.loc[:, present_columns].copy()
    if "Risk Score" in frame.columns:
        frame["Risk Score"] = pd.to_numeric(frame["Risk Score"], errors="coerce").fillna(0.0).map(lambda value: f"{value:.2f}")
    for column in ["Average Amount", "Average Daily Spending", "Average Gap Minutes"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).map(lambda value: f"{value:,.2f}")
    return frame


def _build_chart_frames(metrics_snapshot: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    fraud_trend = metrics_snapshot["Fraud Trend"][-CHART_WINDOW_SIZE:]
    trend_frame = pd.DataFrame({"Transaction": list(range(1, len(fraud_trend) + 1)), "Fraud": fraud_trend})
    fraud_distribution = metrics_snapshot["Fraud Type Distribution"]
    fraud_distribution_frame = pd.DataFrame({"Fraud Type": list(fraud_distribution.keys()), "Count": list(fraud_distribution.values())})
    high_risk_frame = pd.DataFrame(metrics_snapshot["Latest Transactions"])
    if not high_risk_frame.empty and "Risk_Score" in high_risk_frame.columns:
        high_risk_frame["Risk_Score"] = pd.to_numeric(high_risk_frame["Risk_Score"], errors="coerce").fillna(0.0)
        high_risk_frame = high_risk_frame.sort_values("Risk_Score", ascending=False).head(10)
    bank_frame = pd.DataFrame({"Bank": list(metrics_snapshot["Bank Distribution"].keys()), "Fraud Count": list(metrics_snapshot["Bank Distribution"].values())})
    location_frame = pd.DataFrame({"Location": list(metrics_snapshot["Location Distribution"].keys()), "Fraud Count": list(metrics_snapshot["Location Distribution"].values())})
    risk_frame = pd.DataFrame(metrics_snapshot["Latest Transactions"])
    if not risk_frame.empty and "Risk_Score" in risk_frame.columns:
        risk_frame["Risk_Score"] = pd.to_numeric(risk_frame["Risk_Score"], errors="coerce").fillna(0.0)
    return {
        "trend": trend_frame,
        "fraud_distribution": fraud_distribution_frame,
        "high_risk": high_risk_frame,
        "bank": bank_frame,
        "location": location_frame,
        "risk": risk_frame,
    }


def _initialize_state() -> None:
    required_state_factories = {
        "stop_event": threading.Event,
        "input_queue": lambda: queue.Queue(maxsize=MAX_QUEUE_SIZE),
        "output_queue": lambda: queue.Queue(maxsize=MAX_QUEUE_SIZE),
        "metrics": lambda: Metrics(history_limit=TABLE_HISTORY_LIMIT),
        "detector": FraudDetector,
        "prevention_engine": PreventionEngine,
        "streamer": lambda: TransactionStreamer(dataset_path=DATASET_PATH, target_tps=TARGET_TPS),
        "transactions_buffer": lambda: deque(maxlen=TABLE_HISTORY_LIMIT),
        "alert_buffer": lambda: deque(maxlen=ALERT_HISTORY_LIMIT),
        "error_message": lambda: None,
    }

    for key, factory in required_state_factories.items():
        if key not in st.session_state:
            st.session_state[key] = factory()

    if "total_rows" not in st.session_state:
        st.session_state.total_rows = st.session_state.streamer.total_transactions()

    if "runtime_initialized" not in st.session_state:
        st.session_state.runtime_initialized = True

    if not st.session_state.get("producer_thread") or not st.session_state.producer_thread.is_alive():
        producer = threading.Thread(
            target=_produce_transactions,
            args=(st.session_state.streamer, st.session_state.input_queue, st.session_state.stop_event),
            daemon=True,
        )
        st.session_state.producer_thread = producer
        producer.start()

    if not st.session_state.get("consumer_thread") or not st.session_state.consumer_thread.is_alive():
        consumer = threading.Thread(
            target=_consume_transactions,
            args=(
                st.session_state.input_queue,
                st.session_state.output_queue,
                st.session_state.metrics,
                st.session_state.detector,
                st.session_state.prevention_engine,
                st.session_state.stop_event,
            ),
            daemon=True,
        )
        st.session_state.consumer_thread = consumer
        consumer.start()


def _drain_output_queue() -> None:
    output_queue: queue.Queue = st.session_state.output_queue
    while True:
        try:
            item = output_queue.get_nowait()
        except queue.Empty:
            break

        if item is None:
            st.session_state.stop_event.set()
            break

        if isinstance(item, dict) and item.get("__error__"):
            st.session_state.error_message = item["__error__"]
            st.session_state.stop_event.set()
            break

        st.session_state.transactions_buffer.appendleft(item)
        if str(item.get("Fraud_Label", "Normal")) == "Fraud" or str(item.get("Action", "")).upper() in {"VERIFY", "HOLD"}:
            st.session_state.alert_buffer.appendleft(item)


def _render_case_card(case: Dict[str, Any], prevention_engine: PreventionEngine) -> None:
    status = str(case.get("Current Status", "N/A"))
    response = str(case.get("Customer Response", "N/A"))
    case_id = str(case.get("Case ID", "N/A"))
    card_class = "fraud-alert" if status in {"UNDER INVESTIGATION", "ESCALATED", "FRAUD CONFIRMED"} else "banking-card"

    st.markdown(f'<div class="{card_class}">', unsafe_allow_html=True)
    st.markdown(f"**{case_id}**")
    st.write(f"**Case Status:** {status}")
    st.write(f"**Transaction Status:** {case.get('Display Status', status)}")
    st.write(f"**Risk Score:** {float(case.get('Risk Score', 0.0)):.2f}")
    st.write(f"**Transaction Amount:** {case.get('Amount', 'N/A')}")
    st.write(f"**Fraud Type:** {case.get('Fraud Type', 'N/A')}")
    st.write(f"**Detection Reasons:** {case.get('Detection Reasons', 'N/A')}")
    st.write(f"**Behavior Narrative:** {case.get('Behavior Narrative', case.get('Headline', 'N/A'))}")
    st.write(f"**Behavior Change Score:** {float(case.get('Behavior Change Score', 0.0)):.2f}")
    st.write(f"**Recommended Next Action:** {case.get('Recommended Next Action', 'N/A')}")
    st.write(f"**Customer Response:** {response}")
    st.write(f"**Follow-up:** {case.get('Contact Status', 'N/A')}")
    st.write(f"**Current Case Status:** {status} | **Last Updated:** {case.get('Last Updated Time', 'N/A')}")
    st.write(
        f"**Subsequent Transactions:** {case.get('Number of Subsequent Transactions', 0)} | **Suspicious Subsequent Transactions:** {case.get('Number of Suspicious Subsequent Transactions', 0)}"
    )
    st.write(f"**New Devices:** {case.get('New Devices', 0)} | **New Locations:** {case.get('New Locations', 0)}")

    behavioral = case.get("Behavioral Evidence", {})
    if behavioral:
        st.caption("Behavioral Evidence")
        st.write(f"**What happened:** {behavioral.get('What Happened', 'N/A')}")
        st.write(f"**Why unusual:** {behavioral.get('Why Unusual', 'N/A')}")
        st.write(f"**What changed:** {behavioral.get('What Changed', 'N/A')}")
        evidence_points = behavioral.get("Evidence Points", [])
        if evidence_points:
            for point in evidence_points[:5]:
                st.write(f"- {point}")

        normal_vs_current = behavioral.get("Normal Vs Current", [])
        if normal_vs_current:
            comparison_lines = ["CUSTOMER BASELINE        CURRENT EVENT", "─────────────────────────────────────────"]
            for row in normal_vs_current[:4]:
                comparison_lines.append(f"{row.get('label', 'Signal')}: {row.get('baseline', 'N/A')}    {row.get('current', 'N/A')}")
            st.code("\n".join(comparison_lines), language="text")

        timeline = behavioral.get("Behavioral Timeline", [])
        if timeline:
            st.caption("Behavioral Timeline")
            for item in timeline[:6]:
                st.write(f"- {item}")

    timeline = case.get("Timeline", [])
    if timeline:
        st.caption("Case Timeline")
        for event in timeline[-6:]:
            st.write(f"- {event}")

    if status not in {"RELEASED", "CLOSED"}:
        button_columns = st.columns(3)
        if button_columns[0].button("CUSTOMER VERIFIED", key=f"{case_id}-verified"):
            prevention_engine.respond_to_case(case_id, "CUSTOMER VERIFIED")
            st.rerun()
        if button_columns[1].button("VERIFICATION FAILED", key=f"{case_id}-failed"):
            prevention_engine.respond_to_case(case_id, "VERIFICATION FAILED")
            st.rerun()
        if button_columns[2].button("NO RESPONSE", key=f"{case_id}-none"):
            prevention_engine.respond_to_case(case_id, "NO RESPONSE")
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


def render_dashboard() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="collapsed")

    st.markdown(
        f"""
        <style>
            .stApp {{ background: linear-gradient(180deg, #F5F9FF 0%, #EEF5FF 100%); color: {BANKING_THEME['text']}; }}
            [data-testid="metric-container"] {{ background: white; border: 1px solid {BANKING_THEME['border']}; border-radius: 14px; padding: 12px; }}
            .banking-card {{ background: white; border: 1px solid {BANKING_THEME['border']}; border-radius: 16px; padding: 16px; box-shadow: 0 8px 30px rgba(16,36,62,0.06); }}
            .status-pill {{ display: inline-block; padding: 6px 12px; border-radius: 999px; font-weight: 700; color: white; }}
            .critical {{ background: {BANKING_THEME['critical']}; }}
            .warning {{ background: {BANKING_THEME['warning']}; }}
            .normal {{ background: {BANKING_THEME['success']}; }}
            .fraud-alert {{ border-left: 4px solid {BANKING_THEME['critical']}; background: #FFF5F5; padding: 12px 14px; border-radius: 12px; margin-bottom: 10px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    if not DATASET_PATH.exists():
        st.error(f"Missing dataset: {DATASET_PATH}")
        st.stop()

    _initialize_state()
    _drain_output_queue()

    if st.session_state.error_message:
        st.error(st.session_state.error_message)

    snapshot = st.session_state.metrics.snapshot()
    status = _choose_status(snapshot)
    charts = _build_chart_frames(snapshot)
    prevention_snapshot = st.session_state.prevention_engine.snapshot()

    metric_columns = st.columns(8)
    metric_specs = [
        ("Total Transactions", snapshot["Total Transactions"]),
        ("Transactions Per Second", _format_number(snapshot["Transactions Per Second"])),
        ("Fraud Count", snapshot["Fraud Count"]),
        ("Normal Count", snapshot["Normal Count"]),
        ("Fraud Percentage", f"{snapshot['Fraud Percentage']:.2f}%"),
        ("Average Risk Score", f"{snapshot['Average Risk Score']:.2f}"),
        ("Average Latency", f"{snapshot['Average Processing Latency']:.4f} ms"),
        ("Runtime", f"{snapshot['Running Time']:.2f} s"),
    ]
    for column, (label, value) in zip(metric_columns, metric_specs):
        column.metric(label, value)

    st.subheader("Fraud Prevention KPIs")
    prevention_top = st.columns(5)
    prevention_top_specs = [
        ("Transactions Processed", prevention_snapshot["Transactions Processed"]),
        ("Transactions Allowed", prevention_snapshot["Transactions Allowed"]),
        ("Transactions Requiring Verification", prevention_snapshot["Transactions Requiring Verification"]),
        ("Transactions Held", prevention_snapshot["Transactions Held"]),
        ("Fraud Cases Created", prevention_snapshot["Fraud Cases Created"]),
    ]
    for column, (label, value) in zip(prevention_top, prevention_top_specs):
        column.metric(label, value)

    prevention_bottom = st.columns(4)
    prevention_bottom_specs = [
        ("Cases Verified as Legitimate", prevention_snapshot["Cases Verified as Legitimate"]),
        ("Cases Escalated", prevention_snapshot["Cases Escalated"]),
        ("Fraud Confirmed", prevention_snapshot["Fraud Confirmed"]),
        ("Accounts Under Monitoring", prevention_snapshot["Accounts Under Monitoring"]),
    ]
    for column, (label, value) in zip(prevention_bottom, prevention_bottom_specs):
        column.metric(label, value)

    exposure = prevention_snapshot["Estimated Potential Exposure Prevented"]
    st.info(
        f"Estimated Potential Exposure Prevented (synthetic estimate only): ${exposure:,.2f}. This is derived from the demo dataset and is not a real loss figure."
    )

    st.subheader("Active Fraud Cases")
    active_cases = prevention_snapshot["Active Fraud Cases"]
    if not active_cases:
        st.info("No active fraud cases yet. Suspicious transactions will appear here as soon as they are held or require verification.")
    else:
        preview_cases = active_cases[:PREVENTION_CASE_CARD_LIMIT]
        for index in range(0, len(preview_cases), 2):
            card_columns = st.columns(2)
            with card_columns[0]:
                _render_case_card(preview_cases[index], st.session_state.prevention_engine)
            if index + 1 < len(preview_cases):
                with card_columns[1]:
                    _render_case_card(preview_cases[index + 1], st.session_state.prevention_engine)

        if len(active_cases) > PREVENTION_CASE_CARD_LIMIT:
            st.caption(f"Showing the {PREVENTION_CASE_CARD_LIMIT} most critical active cases. Open cases in the table below include the full set.")

        active_case_frame = _case_frame(active_cases)
        if not active_case_frame.empty:
            st.dataframe(active_case_frame, use_container_width=True, hide_index=True, height=260)

    st.subheader("Case Timeline")
    case_options = [case.get("Case ID", "N/A") for case in active_cases]
    if not case_options:
        st.info("No active case timelines to display yet.")
    else:
        selected_case_id = st.selectbox("Select an active case", case_options, index=0)
        selected_case = next((case for case in active_cases if case.get("Case ID") == selected_case_id), None)
        if selected_case is not None:
            for event in selected_case.get("Timeline", []):
                st.write(f"- {event}")

    st.subheader("Account Monitoring")
    suspicious_accounts = [row for row in prevention_snapshot["Account Monitoring"] if row.get("Current Status") != "NORMAL" or row.get("Active Cases", 0)]
    account_frame = _account_frame(suspicious_accounts)
    if account_frame.empty:
        st.info("No suspicious accounts yet.")
    else:
        st.dataframe(account_frame, use_container_width=True, hide_index=True, height=320)

    st.divider()

    left, middle, right = st.columns([1.5, 1.1, 1.1])
    with left:
        st.markdown('<div class="banking-card"><h3>Performance Panel</h3>', unsafe_allow_html=True)
        perf_columns = st.columns(2)
        perf_columns[0].metric("Streaming Status", "Running" if not st.session_state.stop_event.is_set() else "Stopped")
        perf_columns[1].metric("Fraud Engine Status", "Active")
        perf_columns2 = st.columns(2)
        perf_columns2[0].metric("Dashboard Status", "Live")
        perf_columns2[1].metric("Current TPS", _format_number(snapshot["Transactions Per Second"]))
        perf_columns3 = st.columns(2)
        perf_columns3[0].metric("Runtime", f"{snapshot['Running Time']:.2f} s")
        perf_columns3[1].metric("Average Latency", f"{snapshot['Average Processing Latency']:.4f} ms")
        st.markdown("</div>", unsafe_allow_html=True)

    with middle:
        st.markdown('<div class="banking-card"><h3>AI Analytics</h3>', unsafe_allow_html=True)
        highest = snapshot["Highest Risk Transaction"] or {}
        st.write(f"**Current Highest Risk Transaction:** {highest.get('Transaction_ID', 'N/A')}")
        st.write(f"**Most Common Fraud Type:** {snapshot['Most Common Fraud Type']}")
        st.write(f"**Most Targeted Bank:** {snapshot['Most Targeted Bank']}")
        st.write(f"**Most Targeted Location:** {snapshot['Most Targeted Location']}")
        status_class = status.lower()
        st.markdown(f'<span class="status-pill {status_class}">{status}</span>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="banking-card"><h3>System Health</h3>', unsafe_allow_html=True)
        st.progress(min(snapshot["Fraud Percentage"] / 100.0, 1.0))
        st.write(f"**Source:** {DATASET_PATH.name}")
        st.write(f"**Target TPS:** {TARGET_TPS:,}")
        st.write(f"**Rows Loaded:** {st.session_state.total_rows:,}")
        st.write(f"**Input Queue:** {st.session_state.input_queue.qsize():,}")
        st.markdown("</div>", unsafe_allow_html=True)

    table_columns = st.columns([1.7, 1.0])
    with table_columns[0]:
        st.subheader("Live Transaction Table")
        transaction_frame = _transaction_frame(list(st.session_state.transactions_buffer))
        st.dataframe(
            _style_transaction_table(transaction_frame) if not transaction_frame.empty else transaction_frame,
            use_container_width=True,
            hide_index=True,
            height=420,
        )

    with table_columns[1]:
        st.subheader("Live Fraud Alerts")
        alerts = list(st.session_state.alert_buffer)[:ALERT_HISTORY_LIMIT]
        if not alerts:
            st.info("No fraud alerts yet.")
        else:
            for alert in alerts:
                st.markdown(
                    f"""
                    <div class="fraud-alert">
                        <strong>{alert.get('Transaction_ID', 'N/A')}</strong><br>
                        Action: {alert.get('Action', 'N/A')}<br>
                        Status: {alert.get('Status', 'N/A')}<br>
                        Fraud Type: {alert.get('Fraud_Type', 'N/A')}<br>
                        Risk Score: {float(alert.get('Risk_Score', 0.0)):.2f}<br>
                        Detection Reason: {alert.get('Detection_Reason', 'N/A')}<br>
                        Case ID: {alert.get('Case_ID', 'N/A')}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Transactions Per Second")
        trend_frame = charts["trend"]
        if not trend_frame.empty:
            trend_plot = pd.DataFrame({"TPS": [snapshot["Transactions Per Second"]] * len(trend_frame)}, index=trend_frame["Transaction"])
            st.line_chart(trend_plot)
        else:
            st.info("Waiting for data...")

        st.subheader("Fraud vs Normal")
        st.bar_chart(pd.DataFrame({"Category": ["Fraud", "Normal"], "Count": [snapshot["Fraud Count"], snapshot["Normal Count"]]}).set_index("Category"))

        st.subheader("Fraud Type Distribution")
        if charts["fraud_distribution"].empty:
            st.info("No fraud data yet.")
        else:
            st.bar_chart(charts["fraud_distribution"].set_index("Fraud Type"))

        st.subheader("Fraud Trend")
        if not trend_frame.empty:
            st.line_chart(trend_frame.set_index("Transaction")["Fraud"])

    with chart_right:
        st.subheader("Risk Score Distribution")
        risk_frame = charts["risk"]
        if not risk_frame.empty and "Risk_Score" in risk_frame.columns:
            st.bar_chart(risk_frame[["Risk_Score"]].rename(columns={"Risk_Score": "Risk Score"}))
        else:
            st.info("No risk data yet.")

        st.subheader("Top 10 High Risk Transactions")
        high_risk_frame = charts["high_risk"]
        if not high_risk_frame.empty:
            visible_columns = [column for column in ["Transaction_ID", "Risk_Score", "Fraud_Label", "Fraud_Type", "Action", "Status", "Case_ID"] if column in high_risk_frame.columns]
            st.dataframe(high_risk_frame[visible_columns], use_container_width=True, hide_index=True)
        else:
            st.info("No high risk transactions yet.")

        st.subheader("Bank-wise Fraud Count")
        if charts["bank"].empty:
            st.info("No bank data yet.")
        else:
            st.bar_chart(charts["bank"].set_index("Bank"))

        st.subheader("Location-wise Fraud Count")
        if charts["location"].empty:
            st.info("No location data yet.")
        else:
            st.bar_chart(charts["location"].set_index("Location"))


if __name__ == "__main__":
    render_dashboard()
