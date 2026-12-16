"""Streamlit Owner/Admin Console for the Smart Parking Platform (Member 2)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when launched via `streamlit run forecasting/admin_console.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from forecasting.admin_analytics import (
    build_zone_management_table,
    compute_overview_metrics,
    compute_zone_forecasts_from_history,
    compute_zone_utilization_summary,
    history_to_trend_dataframe,
)
from forecasting.admin_client import (
    BackendAdminClient,
    BackendApiError,
    build_manual_occupancy_payload,
    resolve_backend_url,
)
from forecasting.config import (
    BACKUP_PROBABILITY_THRESHOLD,
    DEFAULT_TRUTH_CSV,
    VALID_PREFERENCES,
    ZONE_STALENESS_THRESHOLD_SECONDS,
)
from forecasting.service import (
    ForecastBundle,
    recommend_from_zone_snapshots,
    train_forecast_bundle,
)


@st.cache_resource(show_spinner="Loading LightGBM forecasting models (cached once per session)...")
def _load_cached_forecast_bundle() -> tuple[ForecastBundle | None, str | None]:
    """Train/load the multi-horizon LightGBM bundle once per Streamlit session."""
    if not DEFAULT_TRUTH_CSV.exists():
        return (
            None,
            f"Simulator dataset not found at {DEFAULT_TRUTH_CSV}. "
            "Run `python -m backend.simulator.cli generate --days 14` to enable LightGBM forecasts.",
        )
    try:
        return train_forecast_bundle(DEFAULT_TRUTH_CSV), None
    except Exception as exc:
        return None, f"Forecasting model unavailable: {exc}"


def _render_facility_limitation_notice() -> None:
    st.info(
        "**Facility Registration & Approval Unavailable via API**: "
        "The backend database defines `Facility` (`pending | approved | rejected`) and `Zone` tables, "
        "but `backend/app/routes.py` does not yet expose endpoints to register new facilities, list "
        "pending facilities, or approve/reject them. Those actions cannot be performed from this console "
        "without backend API additions."
    )


def _fetch_histories_for_zones(
    client: BackendAdminClient,
    zones: list[dict[str, Any]],
    limit: int = 288,
) -> dict[str, list[dict[str, Any]]]:
    histories: dict[str, list[dict[str, Any]]] = {}
    for z in zones:
        if z.get("latest") is None:
            continue
        zid = str(z["zone_id"])
        try:
            histories[zid] = client.get_zone_history(zid, limit=limit)
        except BackendApiError:
            histories[zid] = [z["latest"]]
    return histories


def _render_overview_page(
    client: BackendAdminClient,
    zones: list[dict[str, Any]],
    staleness_seconds: float,
    bundle: ForecastBundle | None,
    bundle_error: str | None,
) -> None:
    st.header("Dashboard Overview")

    if not zones:
        st.info("No approved parking zones were returned by the backend (`GET /zones`).")
        _render_facility_limitation_notice()
        return

    metrics = compute_overview_metrics(
        zones,
        staleness_threshold_seconds=staleness_seconds,
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(
        "Approved Zones",
        metrics["total_zones"],
        help="Approved zones returned by GET /zones.",
    )
    col2.metric("Total Capacity", f"{metrics['total_capacity']} slots")
    col3.metric(
        "Est. Occupied",
        f"{metrics['estimated_occupied_slots']}" if metrics["estimated_occupied_slots"] is not None else "No Data",
        help="Sum across zones that have at least one OccupancyUpdate.",
    )
    col4.metric(
        "Est. Free",
        f"{metrics['estimated_free_slots']}" if metrics["estimated_free_slots"] is not None else "No Data",
    )
    col5.metric(
        "Overall Utilization",
        f"{metrics['overall_utilization_pct']}%" if metrics["overall_utilization_pct"] is not None else "No Data",
        help="Calculated strictly over zones with reported occupancy data.",
    )

    st.caption(
        f"Zone reporting status (client-side threshold = {int(staleness_seconds // 60)} min): "
        f"**{metrics['online_zones']} Online** · **{metrics['stale_zones']} Stale** · "
        f"**{metrics['no_data_zones']} No Data** "
        f"(reported capacity: {metrics['reported_capacity']} / {metrics['total_capacity']} slots)."
    )

    if metrics["zones_missing_data"] > 0:
        st.warning(
            f"{metrics['zones_missing_data']} of {metrics['total_zones']} approved zones have no "
            "occupancy updates yet (`latest=null`) and are excluded from utilization averages."
        )

    st.divider()
    st.subheader("Forecasting & Arrival Recommendation Preview")
    if bundle_error:
        st.warning(bundle_error)
    elif bundle is not None and metrics["zones_with_data"] > 0:
        c1, c2, c3, c4 = st.columns(4)
        driver_lat = c1.number_input("Driver Latitude", value=18.5314, format="%.4f")
        driver_lon = c2.number_input("Driver Longitude", value=73.8446, format="%.4f")
        zone_ids = [str(z["zone_id"]) for z in zones]
        primary_choice = c3.selectbox("Primary Zone", options=zone_ids, index=0)
        pref_choice = c4.selectbox("Driver Preference", options=list(VALID_PREFERENCES), index=0)

        if st.button("Compute Arrival Probabilities & Backup Ranking", type="primary"):
            with st.spinner("Running LightGBM forecasts and arrival probability ranking..."):
                histories = _fetch_histories_for_zones(client, zones, limit=288)
                resp = recommend_from_zone_snapshots(
                    bundle=bundle,
                    zones=zones,
                    driver_lat=float(driver_lat),
                    driver_lon=float(driver_lon),
                    histories_by_zone=histories,
                    primary_zone_id=primary_choice,
                    preference=pref_choice,
                )
            if resp.primary_zone is not None:
                p = resp.primary_zone
                st.write(
                    f"**Primary Zone `{p.zone_id}`**: "
                    f"Arrival Probability = **{p.arrival.arrival_probability:.1%}** "
                    f"(Predicted Free ≈ {p.arrival.predicted_free:.1f}/{p.arrival.capacity}, "
                    f"ETA = {p.travel_time.eta_minutes:.1f} min via `{p.travel_time.source}`), "
                    f"`backup_triggered={resp.backup_triggered}` (threshold = {BACKUP_PROBABILITY_THRESHOLD:.0%})."
                )
            if resp.warning:
                st.warning(resp.warning)
            if resp.recommendations:
                rec_rows = [
                    {
                        "Rank": r.rank,
                        "Zone ID": r.evaluation.zone_id,
                        "Facility": r.evaluation.facility_name,
                        "Arrival Prob": f"{r.evaluation.arrival.arrival_probability:.1%}",
                        "Pred Free": f"{r.evaluation.arrival.predicted_free:.1f}/{r.evaluation.arrival.capacity}",
                        "ETA (min)": round(r.evaluation.travel_time.eta_minutes, 1),
                        "Price/hr": r.evaluation.price_per_hour,
                        "Score": r.composite_score,
                        "Meets >=70%": r.meets_threshold,
                    }
                    for r in resp.recommendations
                ]
                st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)
    else:
        st.info("Submit or load occupancy updates to preview live LightGBM arrival recommendations.")

    st.divider()
    _render_facility_limitation_notice()


def _render_zone_management_page(
    client: BackendAdminClient,
    zones: list[dict[str, Any]],
    staleness_seconds: float,
    bundle: ForecastBundle | None,
) -> None:
    st.header("Zone Management")

    if not zones:
        st.info("No approved zones found.")
        _render_facility_limitation_notice()
        return

    f1, f2, f3 = st.columns([1, 1, 1])
    type_filter = f1.selectbox("Filter by Zone Type", ["All", "managed", "open"])
    status_filter = f2.selectbox("Filter by Freshness Status", ["All", "Online", "Stale", "No Data"])
    include_forecasts = f3.checkbox(
        "Include 15m LightGBM Forecast",
        value=bundle is not None,
        disabled=bundle is None,
    )

    forecasts_by_zone: dict[str, dict[str, Any]] = {}
    if include_forecasts and bundle is not None:
        histories = _fetch_histories_for_zones(client, zones, limit=288)
        for z in zones:
            zid = str(z["zone_id"])
            f_res = compute_zone_forecasts_from_history(bundle, z, histories.get(zid, []))
            if f_res is not None:
                forecasts_by_zone[zid] = f_res

    df = build_zone_management_table(
        zones,
        forecasts_by_zone=forecasts_by_zone,
        staleness_threshold_seconds=staleness_seconds,
    )

    if type_filter != "All":
        df = df[df["zone_type"] == type_filter]
    if status_filter != "All":
        df = df[df["status"] == status_filter]

    st.dataframe(df, width="stretch", hide_index=True)
    st.caption(
        "Freshness rule: `effective_age = (now_utc - latest.timestamp) + latest.age_seconds`. "
        f"Zones are marked **Online** when `effective_age <= {int(staleness_seconds)}s` "
        f"({int(staleness_seconds // 60)} min), **Stale** when older, and **No Data** when `latest` is null. "
        "Backend `GET /health` reachability does not mark individual sensors online."
    )

    st.divider()
    st.subheader("Facility Registration & Pending Approvals")
    _render_facility_limitation_notice()


def _render_manual_update_page(
    client: BackendAdminClient,
    zones: list[dict[str, Any]],
) -> None:
    st.header("Manual Occupancy Update")
    st.write("Submit a manual `OccupancyUpdate` payload directly to `POST /occupancy`.")

    if not zones:
        st.warning("No registered zones are available. Cannot submit manual occupancy updates.")
        return

    zone_lookup = {str(z["zone_id"]): z for z in zones}
    selected_zone_id = st.selectbox(
        "Select Target Zone",
        options=list(zone_lookup.keys()),
        format_func=lambda zid: (
            f"{zid} — {zone_lookup[zid].get('facility_name', '')} "
            f"({zone_lookup[zid]['zone_type']}, cap={zone_lookup[zid]['capacity']})"
        ),
    )
    selected_zone = zone_lookup[selected_zone_id]
    capacity = int(selected_zone["capacity"])
    latest = selected_zone.get("latest")

    info_cols = st.columns(4)
    info_cols[0].metric("Facility ID", str(selected_zone["facility_id"]))
    info_cols[1].metric("Zone Type", str(selected_zone["zone_type"]))
    info_cols[2].metric("Capacity", capacity)
    info_cols[3].metric(
        "Current Free Range",
        f"{latest['free_low']}–{latest['free_high']}" if latest else "No Data",
    )

    default_low = int(latest["free_low"]) if latest else max(0, capacity // 2)
    default_high = int(latest["free_high"]) if latest else max(0, capacity // 2)

    with st.form("manual_occupancy_form"):
        c1, c2, c3 = st.columns(3)
        free_low = c1.number_input(
            "Free Slots Lower Bound (`free_low`)",
            min_value=0,
            max_value=capacity,
            value=min(default_low, capacity),
            step=1,
        )
        free_high = c2.number_input(
            "Free Slots Upper Bound (`free_high`)",
            min_value=0,
            max_value=capacity,
            value=min(max(default_low, default_high), capacity),
            step=1,
        )
        confidence = c3.slider(
            "Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.95,
            step=0.01,
            help="Managed zones with confidence >= 0.999 and age=0 require free_low == free_high.",
        )
        st.text("Source: manual | Age (seconds): 0.0 | Interval level: 0.80")
        submitted = st.form_submit_button("Submit Manual Update", type="primary")

    if submitted:
        try:
            payload = build_manual_occupancy_payload(
                zone=selected_zone,
                free_low=int(free_low),
                free_high=int(free_high),
                confidence=float(confidence),
                source="manual",
            )
        except ValueError as exc:
            st.error(f"Validation error: {exc}")
            return

        with st.spinner("Submitting OccupancyUpdate to backend..."):
            try:
                response_data = client.post_occupancy(payload)
            except BackendApiError as exc:
                st.error(f"Submission failed: {exc}")
                return

        st.success(f"Manual occupancy update stored for `{selected_zone_id}`.")
        st.json(response_data)


def _render_analytics_page(
    client: BackendAdminClient,
    zones: list[dict[str, Any]],
    bundle: ForecastBundle | None,
    bundle_error: str | None,
) -> None:
    st.header("Parking Analytics & Forecasting")

    if not zones:
        st.info("No approved zones available for analytics.")
        return

    util_summary = compute_zone_utilization_summary(zones)
    util_df: pd.DataFrame = util_summary["table"]

    high = util_summary["highest_utilization_zone"]
    low = util_summary["lowest_utilization_zone"]

    k1, k2, k3 = st.columns(3)
    if high is not None:
        k1.metric(
            "Highest-Utilization Zone",
            f"{high['zone_id']}",
            f"{high['utilization_pct']}% ({high['estimated_occupied']}/{high['capacity']})",
        )
    else:
        k1.metric("Highest-Utilization Zone", "No Data")

    if low is not None:
        k2.metric(
            "Lowest-Utilization Zone",
            f"{low['zone_id']}",
            f"{low['utilization_pct']}% ({low['estimated_occupied']}/{low['capacity']})",
        )
    else:
        k2.metric("Lowest-Utilization Zone", "No Data")

    k3.metric(
        "Zones With Data",
        f"{util_summary['zones_with_data']} / {len(zones)}",
        help="Zones missing data are excluded from highest/lowest utilization comparisons.",
    )

    st.subheader("Utilization Percentage per Zone")
    chart_df = util_df[util_df["has_data"]].copy()
    if chart_df.empty:
        st.info("No zones have occupancy updates yet (`latest=null`). Cannot render utilization chart.")
    else:
        st.bar_chart(chart_df.set_index("zone_id")[["utilization_pct"]])

    if util_summary["zones_missing_data"] > 0:
        missing_ids = util_df[~util_df["has_data"]]["zone_id"].tolist()
        st.caption(
            "Zones with missing data (distinguished from 0% utilization): "
            + ", ".join(missing_ids)
        )

    with st.expander("Zone Utilization Comparison Table"):
        st.dataframe(util_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Occupancy & Free-Slot Trend Over Time")

    z_col1, z_col2 = st.columns([2, 1])
    selected_zone_id = z_col1.selectbox(
        "Zone for Historical Trend",
        options=[str(z["zone_id"]) for z in zones],
    )
    history_limit = z_col2.slider("History Limit (updates)", min_value=20, max_value=1000, value=200, step=20)

    try:
        history = client.get_zone_history(selected_zone_id, limit=history_limit)
    except BackendApiError as exc:
        st.error(f"Could not fetch history for `{selected_zone_id}`: {exc}")
        return

    trend_df = history_to_trend_dataframe(history)
    if trend_df.empty:
        st.info(f"No historical occupancy updates recorded yet for `{selected_zone_id}`.")
    else:
        st.line_chart(trend_df.set_index("timestamp")[["occupied_est", "free_mid"]])

        src_counts = trend_df["source"].value_counts().rename_axis("source").reset_index(name="updates")
        c_left, c_right = st.columns([1, 2])
        c_left.write("**Observation Sources in Window**")
        c_left.dataframe(src_counts, width="stretch", hide_index=True)

        selected_zone = next(z for z in zones if str(z["zone_id"]) == selected_zone_id)
        c_right.write("**LightGBM Horizon Forecast (15m / 30m / 60m)**")
        if bundle_error:
            c_right.warning(bundle_error)
        elif bundle is not None:
            forecast_info = compute_zone_forecasts_from_history(bundle, selected_zone, history)
            if forecast_info is not None:
                f_rows = [
                    {
                        "Horizon (min)": h,
                        "Pred Occupied": forecast_info["predicted_occupied_by_horizon"][h],
                        "Pred Free": forecast_info["predicted_free_by_horizon"][h],
                    }
                    for h in sorted(forecast_info["predicted_free_by_horizon"])
                ]
                c_right.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)

        with st.expander("Raw History Records"):
            st.dataframe(trend_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="ParkTwin AI — Owner/Admin Console",
        layout="wide",
    )

    with st.sidebar:
        st.title("ParkTwin AI Admin")
        backend_url = st.text_input("Backend API URL", value=resolve_backend_url())
        staleness_minutes = st.slider(
            "Zone Staleness Threshold (min)",
            min_value=1,
            max_value=120,
            value=int(ZONE_STALENESS_THRESHOLD_SECONDS // 60),
            help="Client-side threshold comparing now - latest.timestamp + age_seconds.",
        )
        staleness_seconds = float(staleness_minutes * 60)

        client = BackendAdminClient(base_url=backend_url)
        health = client.check_health()
        if health["online"]:
            st.success(f"Backend Connected ({client.base_url})")
        else:
            st.error(f"Backend Offline ({client.base_url})")
            if health["error"]:
                st.caption(health["error"])

        page = st.radio(
            "Navigation",
            options=[
                "Dashboard Overview",
                "Zone Management",
                "Manual Occupancy Update",
                "Parking Analytics & Forecasting",
            ],
        )
        if st.button("Refresh Data"):
            st.rerun()

    st.title("Smart Parking Platform — Owner/Admin Console")

    if not health["online"]:
        st.error(
            "Cannot reach the Smart Parking backend API. Start it from the repo root with:\n\n"
            "`uvicorn backend.app.main:app --reload`"
        )
        _render_facility_limitation_notice()
        return

    try:
        zones = client.list_zones()
    except BackendApiError as exc:
        st.error(f"Failed to load zones from backend: {exc}")
        return

    bundle, bundle_error = _load_cached_forecast_bundle()

    if page == "Dashboard Overview":
        _render_overview_page(client, zones, staleness_seconds, bundle, bundle_error)
    elif page == "Zone Management":
        _render_zone_management_page(client, zones, staleness_seconds, bundle)
    elif page == "Manual Occupancy Update":
        _render_manual_update_page(client, zones)
    else:
        _render_analytics_page(client, zones, bundle, bundle_error)


if __name__ == "__main__":
    main()
