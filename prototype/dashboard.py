"""Streamlit dashboard for facility capacity, recommendations, and thesis results."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
import dash_data as dd

API = os.environ.get("API_URL", "http://localhost:8000")
API_TIMEOUT = (5, 90)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

st.set_page_config(page_title="Gandaki referral prototype", layout="wide")
st.title("Gandaki referral coordination")
st.caption(
    "Decision-support prototype. Capacity figures are synthetic unless marked as register data. "
)


@st.cache_data(ttl=10)
def api_get(path):
    with st.spinner("Loading data (the API may be waking up)..."):
        response = requests.get(f"{API.rstrip('/')}{path}", timeout=API_TIMEOUT)
    response.raise_for_status()
    return response.json()


def api_down(error):
    st.error(f"API request failed at {API}: {error}")


tab1, tab2, tab3 = st.tabs(["Capacity map", "Recommend", "Experiment results"])

with tab1:
    facs, origins = [], []
    try:
        facs = api_get("/facilities")
    except requests.RequestException as error:
        api_down(error)

    if facs:
        try:
            origins = api_get("/origins")
        except requests.RequestException as error:
            st.warning(
                f"Referring places are unavailable from the API ({error}); "
                "the capacity map will load without their markers."
            )

    if facs:
        need = st.selectbox("Bed type", dd.NEEDS, key="map_need")
        facility_df = dd.facility_frame(facs, need)
        origin_df = dd.origin_frame(origins)
        counts = dd.summary_counts(facility_df)
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Hospitals with these beds", counts["n"])
        metric2.metric("From the register", counts["register"])
        metric3.metric("Reporting free beds", counts["reported"])

        origin_df["radius_px"] = 6
        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                origin_df,
                get_position="[lon, lat]",
                get_radius="radius_px",
                radius_units='"pixels"',
                get_fill_color=[90, 150, 255, 200],
                pickable=False,
            ),
            pdk.Layer(
                "ScatterplotLayer",
                facility_df,
                get_position="[lon, lat]",
                get_radius="radius_px",
                radius_units='"pixels"',
                get_fill_color="color",
                get_line_color="ring",
                stroked=True,
                line_width_min_pixels=3,
                pickable=True,
            ),
            pdk.Layer(
                "TextLayer",
                facility_df,
                get_position="[lon, lat]",
                get_text="name",
                get_size=11,
                get_color=[255, 255, 255, 255],
                get_pixel_offset="label_offset",
                get_text_anchor='"middle"',
                background=True,
                get_background_color=[20, 20, 20, 170],
                billboard=True,
            ),
            pdk.Layer(
                "TextLayer",
                origin_df,
                get_position="[lon, lat]",
                get_text="name",
                get_size=10,
                get_color=[170, 200, 255, 255],
                get_pixel_offset=[0, 14],
                get_text_anchor='"middle"',
            ),
        ]
        points = list(zip(facility_df.lat, facility_df.lon)) + list(
            zip(origin_df.lat, origin_df.lon)
        )
        view = pdk.ViewState(**dd.view_for(points), pitch=0)
        tooltip = {
            "html": (
                "<b>{name}</b><br/>Staffed: {staffed}<br/>Free: {free_text}"
                "<br/>Report: {age_text}<br/>Data: {kind}"
            ),
            "style": {"backgroundColor": "#222", "color": "white"},
        }
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=view,
                tooltip=tooltip,
                map_provider="carto",
                map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
            )
        )
        st.caption(
            "Circle size = staffed beds. Colour = share of beds reported free "
            "(green 30% or more, amber 10 to 30%, red under 10%, grey not reported). "
            "Cyan ring = loaded from the hospital register; no ring = assumed. "
            "Small blue dots = referring places."
        )
        st.dataframe(dd.table_for_display(facility_df), hide_index=True)
        if counts["assumed"]:
            st.warning(
                f"{counts['assumed']} of {counts['n']} hospitals use assumed bed counts. "
                "Load the register with `python prototype/load_register.py <register.xlsx>` "
                "to replace them."
            )

with tab2:
    try:
        origins = api_get("/origins")
    except requests.RequestException as error:
        api_down(error)
        origins = []
    if origins:
        need = st.selectbox("Bed type needed", list(dd.NEEDS), key="rec_need")
        origin = st.selectbox("Referring facility", [item["name"] for item in origins])
        strategy = st.selectbox(
            "Recommendation rule",
            ["S3", "S3-soft", "S4h"],
            format_func=lambda value: {
                "S3": "S3: hard capacity rule",
                "S3-soft": "S3-soft: continuous capacity score",
                "S4h": "S4h: LightGBM forecast",
            }[value],
            key="rec_strategy",
        )
        if st.button("Rank hospitals"):
            try:
                with st.spinner("Getting recommendations..."):
                    response = requests.post(
                        f"{API.rstrip('/')}/recommend",
                        json=dict(need=need, origin=origin, strategy=strategy),
                        timeout=API_TIMEOUT,
                    )
                if response.ok:
                    rows = response.json()
                    if rows:
                        first = rows[0]
                        detail = f"{first['travel_h']} h"
                        if first.get("reason"):
                            detail += f", {first['reason']}"
                        elif first.get("est_free") is not None:
                            detail += f", estimated free: {first['est_free']}"
                        st.success(f"Suggested first: {first['name']} ({detail})")
                        st.dataframe(dd.recommend_table(rows), hide_index=True)
                    else:
                        st.info("No hospital offers this bed type.")
                else:
                    st.error(response.text)
            except requests.RequestException as error:
                api_down(error)

with tab3:
    verdicts = dd.read_csv_safe(os.path.join(RES, "tables", "T0_verdicts.csv"))
    if verdicts is not None:
        st.subheader("Hypothesis verdicts")
        st.dataframe(verdicts, hide_index=True)

    figures = dd.list_figures(RES)
    if not figures:
        st.info("No figures yet. Run `python run_all.py` (or `python make_results.py`) to generate them.")
    for index in range(0, len(figures), 2):
        columns = st.columns(2)
        for column, (path, caption) in zip(columns, figures[index : index + 2]):
            column.image(path, caption=caption)

    tables = dd.list_tables(RES)
    if tables:
        with st.expander("All result tables"):
            selected_table = st.selectbox("Table", tables)
            table_path = os.path.join(RES, "tables", selected_table)
            st.dataframe(pd.read_csv(table_path).round(3), hide_index=True)
