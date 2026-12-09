"""Data preparation for the dashboard. No Streamlit or network code here, so it can be unit-tested."""
import os, math
import pandas as pd

GREY, RED, AMBER, GREEN = [130, 130, 130, 200], [220, 60, 60, 225], [240, 170, 40, 225], [60, 180, 100, 225]
RING = [0, 200, 255, 255]                # cyan ring = facility loaded from the hospital register
NEEDS = ("general", "icu", "obstetric")

FIGURES = [   # (file, caption); only files that exist are shown, in this order
    ("fig1_strategies_by_load.png", "Strategies compared at three demand levels, including the information-free controls."),
    ("fig2_value_vs_staleness.png", "Value of capacity information as reports get older (offered load 0.7)."),
    ("fig3_herding.png", "Herding index against reporting interval: stale reports concentrate referrals on a few hospitals."),
    ("fig4_sensitivity.png", "Which assumptions matter: Morris and Sobol screening, and one-at-a-time changes."),
    ("fig5_register_calibration.png", "Headline comparison at register bed counts and across referral shares."),
    ("fig6_monsoon_closures.png", "Monsoon road closures: re-referral rate and 95th percentile time to admission."),
]


def source_kind(source):
    """'register' if the facility came from the hospital register, else 'assumed'."""
    return "register" if str(source or "").strip().lower().startswith("register") else "assumed"


def free_color(share):
    if share is None or (isinstance(share, float) and math.isnan(share)):
        return GREY
    return RED if share <= 0.10 else AMBER if share < 0.30 else GREEN


def facility_frame(facs, need):
    """One row per facility that has staffed beds of this type, ready for the map and the table."""
    rows = []
    for f in facs:
        staffed = int((f.get("beds") or {}).get(need, 0))
        if staffed <= 0:
            continue
        free = (f.get("free") or {}).get(need)
        age = f.get("reported_age_h")
        share = None if free is None else free / staffed
        kind = source_kind(f.get("source"))
        rows.append(dict(id=f["id"], name=f["name"], lat=f["lat"], lon=f["lon"], staffed=staffed, free=free, free_share=share,
                         age_h=age, kind=kind, source=f.get("source") or "",
                         color=free_color(share), ring=RING if kind == "register" else [0, 0, 0, 0],
                         free_text="not reported" if free is None else f"{free} of {staffed}",
                         age_text="no report yet" if age is None else (f"{age:.1f} h ago" if age >= 0.1 else "just now")))
    df = pd.DataFrame(rows, columns=["id", "name", "lat", "lon", "staffed", "free", "free_share", "age_h", "kind", "source",
                                     "color", "ring", "free_text", "age_text"])
    if len(df):
        top = df.staffed.max()
        df["radius_px"] = (9 + 21 * (df.staffed / top) ** 0.5).round(1)
        df["label_offset"] = label_offsets(df.lat, df.lon)
    else:
        df["radius_px"] = []; df["label_offset"] = []
    return df


def label_offsets(lats, lons, cell=0.06):
    """Pixel offsets [dx, dy] for map labels. Nearby hospitals are fanned out and stacked."""
    seen, out = {}, []
    for la, lo in zip(lats, lons):
        key = (round(la / cell), round(lo / cell))
        k = seen.get(key, 0); seen[key] = k + 1
        out.append([0, -45] if k == 0 else [(-1 if k % 2 else 1) * 140, -45 - 28 * ((k - 1) // 2)])
    return out


def origin_frame(origins):
    return pd.DataFrame([dict(name=o["name"], lat=o["lat"], lon=o["lon"]) for o in origins], columns=["name", "lat", "lon"])


def view_for(points, width_px=900):
    """Centre and zoom that fit all points (web-mercator, a little padding)."""
    pts = [(la, lo) for la, lo in points if la is not None and lo is not None]
    if not pts:
        return dict(latitude=28.2, longitude=84.0, zoom=7.5)
    la = [p[0] for p in pts]; lo = [p[1] for p in pts]
    clat = (min(la) + max(la)) / 2
    span = max(max(la) - min(la), (max(lo) - min(lo)) * math.cos(math.radians(clat)), 0.05) * 1.35
    zoom = math.log2(width_px / 256.0 * 360.0 / span)
    return dict(latitude=clat, longitude=(min(lo) + max(lo)) / 2, zoom=round(max(5.0, min(12.0, zoom)), 2))


def summary_counts(df):
    return dict(n=len(df), register=int((df.kind == "register").sum()), assumed=int((df.kind == "assumed").sum()),
                reported=int(df.free.notna().sum()) if len(df) else 0)


def table_for_display(df):
    out = df[["name", "staffed", "free_text", "age_text", "kind", "source"]].copy()
    out.columns = ["Hospital", "Staffed beds", "Free beds (last report)", "Report age", "Data", "Source note"]
    return out.sort_values("Hospital").reset_index(drop=True)


def recommend_table(rows):
    """API rows -> display table without the internal id; first row flagged as the top pick."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.rename(columns=dict(name="Hospital", travel_h="Travel (h)", est_free="Estimated free", score="Score", reason="Why"))
    cols = [c for c in ["Hospital", "Travel (h)", "Estimated free", "Score", "Why"] if c in df.columns]
    return df[cols]


def list_figures(res_dir):
    figs = os.path.join(res_dir, "figures")
    return [(os.path.join(figs, f), cap) for f, cap in FIGURES if os.path.exists(os.path.join(figs, f))]


def read_csv_safe(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def list_tables(res_dir):
    d = os.path.join(res_dir, "tables")
    return sorted(f for f in os.listdir(d) if f.endswith(".csv")) if os.path.isdir(d) else []
