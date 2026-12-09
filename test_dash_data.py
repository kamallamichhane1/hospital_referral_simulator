import os, sys, math, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "prototype")); sys.path.insert(0, HERE)
import pandas as pd
import dash_data as dd
import recommender
from referral_sim_core import DESTS, ORIGINS


def facs(free=None, source="ASSUMED"):
    out = []
    for i, (name, lat, lon, b) in enumerate(DESTS):
        out.append(dict(id=i, name=name, lat=lat, lon=lon, beds=dict(general=b[0], icu=b[1], obstetric=b[2]), source=source,
                        free=(free or {}).get(i), reported_age_h=(0.5 if (free or {}).get(i) else None)))
    return out


def test_source_kind():
    assert dd.source_kind("register conflict; beds reported") == "register" and dd.source_kind("ASSUMED") == "assumed"
    assert dd.source_kind(None) == "assumed" and dd.source_kind("") == "assumed"


def test_free_color_thresholds():
    assert dd.free_color(None) == dd.GREY and dd.free_color(float("nan")) == dd.GREY
    assert dd.free_color(0.0) == dd.RED and dd.free_color(0.10) == dd.RED
    assert dd.free_color(0.11) == dd.AMBER and dd.free_color(0.29) == dd.AMBER
    assert dd.free_color(0.30) == dd.GREEN and dd.free_color(1.0) == dd.GREEN


def test_facility_frame_filters_by_bed_type_and_computes_share():
    f = facs(free={0: dict(general=30, icu=1, obstetric=4)})
    gen, icu, ob = (dd.facility_frame(f, n) for n in ("general", "icu", "obstetric"))
    assert len(gen) == 7 and len(icu) == 4 and len(ob) == 8          # MCH has no general or ICU beds; 4 hospitals have ICU
    row = gen[gen.id == 0].iloc[0]
    assert row.free == 30 and abs(row.free_share - 0.1) < 1e-9 and row.color == dd.RED and row.free_text == "30 of 300"
    assert gen[gen.id == 1].iloc[0].free_text == "not reported" and gen[gen.id == 1].iloc[0].color == dd.GREY
    assert gen.radius_px.between(9, 30).all() and gen.radius_px.max() == 30.0   # biggest hospital gets the biggest marker


def test_register_rows_get_a_ring_and_counts():
    f = facs(source="register OPERATING; beds reported"); f[0]["source"] = "ASSUMED"
    df = dd.facility_frame(f, "general"); c = dd.summary_counts(df)
    assert c["register"] == 6 and c["assumed"] == 1 and c["reported"] == 0
    assert df[df.kind == "register"].iloc[0].ring == dd.RING and df[df.kind == "assumed"].iloc[0].ring == [0, 0, 0, 0]


def test_label_offsets_fan_out_clustered_hospitals_only():
    offs = dd.label_offsets([28.21, 28.20, 28.23, 28.20, 27.65], [83.99, 83.97, 84.00, 83.98, 84.12])
    assert offs[0] == [0, -45] and offs[4] == [0, -45]                  # first in a cell / isolated: default place
    pokhara = [tuple(o) for o in offs[:4]]
    assert len(set(pokhara)) == 4                                        # four Pokhara labels, four distinct positions


def test_view_fits_all_points():
    pts = [(o[1], o[2]) for o in ORIGINS] + [(d[1], d[2]) for d in DESTS]
    v = dd.view_for(pts)
    assert 27.6 < v["latitude"] < 28.8 and 83.2 < v["longitude"] < 84.7 and 5 <= v["zoom"] <= 12
    assert dd.view_for([])["zoom"] == 7.5
    assert dd.view_for([(28.2, 84.0)])["zoom"] <= 12                      # single point: no divide-by-zero


def test_recommender_reason_matches_penalty():
    rows = recommender.rank("obstetric", 4, {2: 0}, {})
    full = next(r for r in rows if r["dest"] == 2)
    assert full["est_free"] == 0 and "penalty" in full["reason"] and full["score"] - full["travel_h"] > 40
    ok = rows[0]; assert "free bed" in ok["reason"] and "penalty" not in ok["reason"]
    assert all(("penalty" in r["reason"]) == (r["est_free"] < 1) for r in rows)
    one = recommender.rank("icu", 4, {0: 1}, {})           # singular wording
    assert next(r for r in one if r["dest"] == 0)["reason"] == "about 1 free bed estimated"


def test_recommend_table_has_no_internal_id():
    t = dd.recommend_table(recommender.rank("general", 0, {}, {}))
    assert list(t.columns) == ["Hospital", "Travel (h)", "Estimated free", "Score", "Why"]
    assert dd.recommend_table([]).empty


def test_list_figures_only_existing_in_order(tmp_path):
    figs = tmp_path / "figures"; figs.mkdir()
    for n in ("fig3_herding.png", "fig1_strategies_by_load.png"):
        (figs / n).write_bytes(b"x")
    got = [os.path.basename(p) for p, _ in dd.list_figures(str(tmp_path))]
    assert got == ["fig1_strategies_by_load.png", "fig3_herding.png"]
    assert dd.list_figures(str(tmp_path / "none")) == []


def test_real_results_folder_figures_all_listed():
    res = os.path.join(HERE, "results")
    present = {f for f in os.listdir(os.path.join(res, "figures"))} if os.path.isdir(os.path.join(res, "figures")) else set()
    listed = {os.path.basename(p) for p, _ in dd.list_figures(res)}
    assert present == listed, f"figures on disk but not on the dashboard: {present - listed}"
    assert dd.list_tables(res) and dd.read_csv_safe(os.path.join(res, "tables", "T0_verdicts.csv")) is not None
