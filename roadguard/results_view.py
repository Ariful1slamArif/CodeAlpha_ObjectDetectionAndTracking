"""Results shown by both the local dashboard and the website."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from roadguard.storage import EvidenceStore

# The same six hues for a light and a dark page.
LIGHT_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
DARK_SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]
LEVEL_ICONS = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
LEVEL_BADGES = {
    "Low": ("green", ":material/check_circle:"),
    "Medium": ("orange", ":material/error:"),
    "High": ("red", ":material/warning:"),
}


def series_colours() -> list[str]:
    """Chart colours that fit the page theme."""
    return DARK_SERIES if st.get_option("theme.base") == "dark" else LIGHT_SERIES


def time_chart(data: pd.DataFrame, column: str, title: str) -> alt.LayerChart:
    """Line chart over video time, one line per lane, with a hover tooltip."""
    lanes = list(data["lane"].unique())
    x = alt.X("video_time_s:Q", title="Video time (s)", axis=alt.Axis(grid=False))
    base = alt.Chart(data).encode(
        x=x,
        y=alt.Y(f"{column}:Q", title=title, scale=alt.Scale(zero=True)),
        color=alt.Color(
            "lane:N", title="Lane",
            scale=alt.Scale(domain=lanes, range=series_colours()[: max(len(lanes), 1)]),
        ),
        tooltip=[
            alt.Tooltip("lane", title="Lane"),
            alt.Tooltip("video_time_s", title="Time (s)", format=".1f"),
            alt.Tooltip("vehicles", title="Vehicles"),
            alt.Tooltip("speed_px_per_s", title="Speed (px/s)", format=".0f"),
            alt.Tooltip("level", title="Congestion"),
        ],
    )
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["video_time_s"], empty=False)
    points = base.mark_circle(size=70).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0))
    ).add_params(nearest)
    return (base.mark_line(strokeWidth=2) + points).properties(height=260)


def show_counts(store: EvidenceStore, run_id: int) -> None:
    """Counts by class and direction, and congestion over time."""
    crossings = pd.DataFrame(store.rows("crossings", run_id))
    congestion = pd.DataFrame(store.rows("congestion", run_id))
    if crossings.empty:
        st.info("No vehicle has crossed the counting line in this run.")
    else:
        st.subheader("Vehicles counted")
        totals = crossings["direction"].value_counts()
        for column, (direction, total) in zip(st.columns(len(totals) + 1), totals.items()):
            column.metric(direction.capitalize(), total)
        table = crossings.groupby(["class_name", "direction"]).size().reset_index(name="vehicles")
        bars = alt.Chart(table).encode(
            y=alt.Y("class_name:N", title=None, sort="-x"),
            x=alt.X("vehicles:Q", title="Vehicles", axis=alt.Axis(tickMinStep=1)),
            tooltip=["class_name", "direction", "vehicles"],
        )
        labels = bars.mark_text(align="left", dx=4, color="gray").encode(text="vehicles:Q")
        shapes = bars.mark_bar(size=16, cornerRadiusEnd=4, color=series_colours()[0])
        st.altair_chart(
            (shapes + labels).properties(height=130).facet(row=alt.Row("direction:N", title=None))
        )

    if not congestion.empty:
        st.subheader("Congestion over time")
        latest = congestion.groupby("lane", sort=False).tail(1)
        for column, row in zip(st.columns(len(latest)), latest.itertuples()):
            colour, icon = LEVEL_BADGES[row.level]
            column.markdown(f"**{row.lane}**")
            column.badge(row.level, color=colour, icon=icon)
        st.altair_chart(time_chart(congestion, "vehicles", "Vehicles in lane"))
        st.altair_chart(time_chart(congestion, "speed_px_per_s", "Typical speed (px/s)"))
        st.caption("Speed is in image pixels per second. The camera is not calibrated, so it is not km/h.")
        with st.expander("Show the numbers"):
            st.dataframe(congestion.drop(columns=["id", "run_id"]), hide_index=True)


def show_alerts(store: EvidenceStore, run_id: int) -> None:
    """Alert snapshots."""
    alerts = store.rows("alerts", run_id)
    if not alerts:
        st.info("No wrong-way vehicle was found in this run.")
        return
    columns = st.columns(3)
    for index, alert in enumerate(alerts):
        with columns[index % 3].container(border=True):
            if Path(alert["snapshot"]).is_file():
                st.image(alert["snapshot"])
            else:
                st.caption("Snapshot file is missing")
            st.markdown(f"**#{alert['track_id']} {alert['class_name']}** in {alert['lane']}")
            st.caption(f"Video time {alert['video_time_s']:.1f} s, logged {alert['logged_at']}")


def show_downloads(store: EvidenceStore, run_id: int, output: Path | None) -> None:
    """CSV and annotated video."""
    st.download_button(
        "Download alerts (CSV)", store.alerts_csv(run_id).encode("utf-8-sig"),
        f"roadguard_alerts_run{run_id}.csv", "text/csv",
    )
    if output and output.is_file():
        video = output.read_bytes()
        st.download_button("Download annotated video (MP4)", video, output.name, "video/mp4")
        st.video(video)
    else:
        st.info("The annotated video of this run is not on this computer any more.")
