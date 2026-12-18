"""Read-only Streamlit dashboard for persisted alerts."""

from pathlib import Path
import sys
import tempfile

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard.data import (
    alerts_csv_bytes,
    camera_counts,
    camera_rows,
    default_db_path,
    filters_from_choices,
    group_counts,
    level_counts,
    repo_root,
    resolve_snapshot,
    rule_counts,
    source_choices,
)
from src.storage.database import AlertStore


EMPTY_MESSAGE = (
    "No alerts yet. Import a JSON Lines file on the Reports page, or run "
    "src\\alerts\\demo.py with --save-jsonl and import it."
)
TABLE_COLUMNS = [
    "id", "created_at", "video_time_s", "camera", "track", "group", "level", "score", "rules",
]


def _alert_table_rows(alerts: list[dict]) -> list[dict]:
    return [
        {
            "id": alert["id"],
            "created_at": alert["created_at"],
            "video_time_s": alert["video_time_s"],
            "camera": alert["camera_name"],
            "track": alert["track_id"],
            "group": alert["group"],
            "level": alert["level"],
            "score": alert["score"],
            "rules": alert["rules"],
        }
        for alert in alerts
    ]


def _show_chart(title: str, values: dict[str, int]) -> None:
    st.subheader(title)
    if values:
        chart_data = pd.DataFrame({"Alerts": list(values.values())}, index=list(values.keys()))
        st.bar_chart(chart_data)
    else:
        st.caption("No chart data yet.")


def _current_filters() -> dict:
    return filters_from_choices(
        st.session_state.get("alert_level_filter", "All"),
        st.session_state.get("alert_group_filter", "All"),
        st.session_state.get("alert_camera_filter", "All"),
        st.session_state.get("alert_source_filter", "All"),
    )


def _render_overview(store: AlertStore, summary: dict) -> None:
    st.header("Overview")
    first = summary["max_score"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total alerts", summary["total"])
    c2.metric("HIGH", level_counts(summary)["HIGH"])
    c3.metric("MEDIUM", level_counts(summary)["MEDIUM"])
    c4.metric("Highest score", first)

    chart_columns = st.columns(2)
    with chart_columns[0]:
        _show_chart("Alerts by level", level_counts(summary))
        _show_chart("Alerts by group", group_counts(summary))
    with chart_columns[1]:
        _show_chart("Alerts by rule", rule_counts(summary))
        _show_chart("Alerts by camera", camera_counts(summary))

    st.subheader("5 newest alerts")
    newest = store.list_alerts(limit=5, newest_first=True)
    st.dataframe(pd.DataFrame(_alert_table_rows(newest), columns=TABLE_COLUMNS))


def _render_alerts(store: AlertStore, summary: dict) -> None:
    st.header("Alerts")
    levels = ["All", "HIGH", "MEDIUM"]
    groups = ["All", *sorted(group_counts(summary))]
    cameras = ["All", *sorted(camera_counts(summary))]
    sources = ["All", *source_choices(store)]
    st.sidebar.selectbox("Level", levels, key="alert_level_filter")
    st.sidebar.selectbox("Group", groups, key="alert_group_filter")
    st.sidebar.selectbox("Camera", cameras, key="alert_camera_filter")
    st.sidebar.selectbox("Source", sources, key="alert_source_filter")
    limit = st.number_input("Maximum rows", min_value=1, max_value=1000, value=100, step=1)
    filters = _current_filters()
    total = store.count(**filters)
    alerts = store.list_alerts(**filters, limit=int(limit), newest_first=True)
    table_rows = _alert_table_rows(alerts)
    st.dataframe(pd.DataFrame(table_rows, columns=TABLE_COLUMNS))
    st.text(f"Showing {len(alerts)} of {total} alerts")

    if not alerts:
        return
    ids = [int(alert["id"]) for alert in alerts]
    chosen_id = st.selectbox("Choose alert by ID", ids, key="selected_alert_id")
    chosen = next(alert for alert in alerts if int(alert["id"]) == int(chosen_id))
    st.subheader("Selected alert")
    snapshot = resolve_snapshot(chosen["snapshot_path"])
    if snapshot is None:
        st.warning("Snapshot file not found or not in the allowed folder")
        st.text(f"Stored snapshot path: {chosen['snapshot_path']}")
    else:
        st.image(str(snapshot))
    st.text(f"Level: {chosen['level']}")
    st.text(f"Score: {chosen['score']}")
    st.text("Rules: " + ", ".join(chosen["rules"]))
    st.text("Reasons:")
    for reason in chosen["reasons"]:
        st.text(reason)
    st.text(f"Camera: {chosen['camera_name']}")
    st.text(f"Source: {chosen['source']}")
    st.text(f"Track ID: {chosen['track_id']}")
    st.text(f"Group: {chosen['group']}")
    st.text(f"Video time: {chosen['video_time_s']}")
    st.text(f"Created at: {chosen['created_at']}")
    st.text(f"Box: {chosen['box']}")


def _render_cameras(store: AlertStore) -> None:
    st.header("Cameras")
    rows = camera_rows(store)
    st.dataframe(
        pd.DataFrame(
            rows,
            columns=["camera_name", "total_alerts", "high_alerts", "medium_alerts", "last_alert_at"],
        )
    )
    st.caption("Based on the saved alerts only. Real camera health monitoring is not implemented.")


def _render_reports(store: AlertStore | None, db_path: Path, summary: dict) -> None:
    st.header("Reports")
    st.subheader("Saved alert summary")
    st.text(f"Total: {summary['total']}")
    st.text(f"By level: {level_counts(summary)}")
    st.text(f"By group: {group_counts(summary)}")
    st.text(f"By camera: {camera_counts(summary)}")
    st.text(f"By rule: {rule_counts(summary)}")
    st.text(f"First alert time: {summary['first_created_at']}")
    st.text(f"Last alert time: {summary['last_created_at']}")
    st.text(f"Maximum score: {summary['max_score']}")

    filters = _current_filters()
    csv_data = alerts_csv_bytes(store, **filters) if store is not None else b""
    st.download_button(
        "Download alerts as CSV",
        data=csv_data,
        file_name="alerts.csv",
        mime="text/csv",
        disabled=store is None,
    )

    st.subheader("Import alerts")
    uploaded = st.file_uploader("Choose a .jsonl file", type=["jsonl"], key="alerts_jsonl_upload")
    if st.button("Import", disabled=uploaded is None, key="import_alerts_button"):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(uploaded.getvalue())
            import_store = store if store is not None else AlertStore(db_path)
            inserted, skipped = import_store.import_jsonl(temporary_path)
            st.session_state["dashboard_import_result"] = (inserted, skipped)
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    import_result = st.session_state.pop("dashboard_import_result", None)
    if import_result is not None:
        st.success(f"Inserted: {import_result[0]}. Skipped: {import_result[1]}.")


def main() -> None:
    st.set_page_config(page_title="Border Surveillance Alert Dashboard", layout="wide")
    st.title("Border Surveillance Alert Dashboard")
    st.caption(
        "Prototype. Alerts are created by the rule-based system from the analysed video. "
        "A human operator must make the final decision."
    )
    st.sidebar.header("Dashboard settings")
    initial_db_path = default_db_path()
    db_path_text = st.sidebar.text_input("Database path", value=str(initial_db_path), key="dashboard_db_path")
    st.sidebar.button("Refresh", key="refresh_dashboard")
    page = st.sidebar.selectbox(
        "Page", ["Overview", "Alerts", "Cameras", "Reports"], key="page_selector"
    )

    db_path = Path(db_path_text).expanduser()
    if not db_path.is_absolute():
        db_path = repo_root() / db_path
    st.sidebar.text(f"Database: {db_path}")

    store = None
    summary = {
        "total": 0,
        "by_level": {},
        "by_group": {},
        "by_camera": {},
        "by_rule": {},
        "first_created_at": None,
        "last_created_at": None,
        "max_score": 0,
    }
    if db_path.is_file():
        try:
            store = AlertStore(db_path)
            summary = store.summary()
        except Exception as exc:
            st.sidebar.text("Total alerts: 0")
            st.error(f"Could not read the alerts database: {exc}")
            return
    total = int(summary["total"])
    st.sidebar.text(f"Total alerts: {total}")

    if total == 0:
        st.info(EMPTY_MESSAGE)
    if page == "Overview":
        if store is not None:
            _render_overview(store, summary)
    elif page == "Alerts":
        if store is not None:
            _render_alerts(store, summary)
    elif page == "Cameras":
        if store is not None:
            _render_cameras(store)
    elif page == "Reports":
        _render_reports(store, db_path, summary)


if __name__ == "__main__":
    main()
