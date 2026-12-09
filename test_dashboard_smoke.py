"""Runs prototype/dashboard.py top to bottom against stand-in streamlit, pydeck and requests modules.
It checks the dashboard's own logic (names, columns, tooltips, flow, error paths), NOT real rendering: look at the
page once with `python start.py`."""
import os, re, sys, types, runpy, contextlib
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "prototype")); sys.path.insert(0, HERE)
import pandas as pd
try:
    import requests as REAL_REQUESTS            # patched in place (get/post only), never replaced: other libraries use the rest of it
except ImportError:
    REAL_REQUESTS = None
import recommender
from referral_sim_core import DESTS, ORIGINS

PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class Rec:
    def __init__(self): self.calls = []
    def log(self, kind, *a, **k): self.calls.append((kind, a, k))
    def kinds(self, k): return [c for c in self.calls if c[0] == k]


def install(rec, api_down=False, origins_missing=False, post_status=200, empty_ranking=False, free=None):
    facs = [dict(id=i, name=n, lat=la, lon=lo, beds=dict(general=b[0], icu=b[1], obstetric=b[2]),
                 source="register OPERATING; beds reported" if i < 2 else "ASSUMED",
                 free=(free or {}).get(i), reported_age_h=0.4 if (free or {}).get(i) else None)
             for i, (n, la, lo, b) in enumerate(DESTS)]
    origins = [dict(name=o[0], lat=o[1], lon=o[2]) for o in ORIGINS]

    class Resp:
        def __init__(s, data, ok=True, text="", status_code=None):
            s._d, s.ok, s.text, s.status_code = data, ok, text, status_code or (200 if ok else 422)
        def json(s): return s._d
        def raise_for_status(s):
            if not s.ok:
                error = getattr(req, "HTTPError", RuntimeError)
                raise error(s.text or "http error")

    req = REAL_REQUESTS if REAL_REQUESTS is not None else types.ModuleType("requests")
    def get(url, timeout=None):
        if api_down:
            error = getattr(req, "ConnectionError", ConnectionError)
            raise error("refused")
        if origins_missing and url.endswith("/origins"):
            return Resp(None, ok=False, text="404 Not Found", status_code=404)
        return Resp(facs if url.endswith("/facilities") else origins)
    def post(url, json=None, timeout=None):
        rec.log("post", url, json)
        if post_status != 200: return Resp(None, ok=False, text="bad need")
        rows = [] if empty_ranking else recommender.rank(json["need"], 4, {}, {})
        return Resp(rows)
    req.get, req.post = get, post

    class CM:
        def __enter__(s): return s
        def __exit__(s, *a): return False
        def metric(s, *a, **k): rec.log("metric", *a, **k)
        def image(s, *a, **k): rec.log("image", *a, **k)
    st = types.ModuleType("streamlit")
    for n in ("set_page_config", "title", "caption", "error", "warning", "success", "info", "subheader", "dataframe", "pydeck_chart"):
        setattr(st, n, (lambda n: lambda *a, **k: rec.log(n, *a, **k))(n))
    st.cache_data = lambda *a, **k: (lambda f: f)
    st.spinner = lambda *a, **k: CM()
    st.tabs = lambda names: [CM() for _ in names]
    st.columns = lambda n: [CM() for _ in range(n if isinstance(n, int) else len(n))]
    st.expander = lambda *a, **k: CM()
    st.selectbox = lambda label, options, key=None, **k: (rec.log("selectbox", label, list(options)), list(options)[0])[1]
    st.button = lambda *a, **k: True

    class Layer:
        def __init__(s, kind, data=None, **kw): s.kind, s.data, s.kw = kind, data, kw
    pdk = types.ModuleType("pydeck")
    pdk.Layer = Layer; pdk.ViewState = lambda **k: k
    pdk.Deck = lambda **k: types.SimpleNamespace(**k)
    for name, mod in (("requests", req), ("streamlit", st), ("pydeck", pdk)):
        if name == "requests" and REAL_REQUESTS is not None:
            continue                                     # real module stays in sys.modules
        sys.modules[name] = mod


@contextlib.contextmanager
def stubs(**kw):
    saved = {n: sys.modules.get(n) for n in ("requests", "streamlit", "pydeck")}
    orig = (REAL_REQUESTS.get, REAL_REQUESTS.post) if REAL_REQUESTS is not None else None
    rec = Rec(); install(rec, **kw)
    try:
        yield rec
    finally:
        if orig:
            REAL_REQUESTS.get, REAL_REQUESTS.post = orig
        for n, m in saved.items():
            if m is None: sys.modules.pop(n, None)
            else: sys.modules[n] = m


def run():
    runpy.run_path(os.path.join(HERE, "prototype", "dashboard.py"), run_name="dash_test")


def test_dashboard_runs_and_map_layers_are_wired_to_real_columns():
    with stubs(free={0: dict(general=20, icu=2, obstetric=3)}) as rec:
        run()
        assert not rec.kinds("error"), rec.kinds("error")
        deck = rec.kinds("pydeck_chart")[0][1][0]
        assert len(deck.layers) == 4
        assert deck.map_provider == "carto"
        assert deck.map_style == "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
        scatter_layers = [L for L in deck.layers if L.kind == "ScatterplotLayer"]
        assert len(scatter_layers) == 2
        assert all(L.kw["radius_units"] == '"pixels"' for L in scatter_layers)
        for L in deck.layers:
            cols = set(L.data.columns)
            for key, v in L.kw.items():
                if key.startswith("get_") and isinstance(v, str) and PLAIN.match(v):       # column name used as accessor
                    assert v in cols, f"{L.kind}.{key} uses missing column '{v}'"
            m = re.search(r"\[(\w+), (\w+)\]", L.kw["get_position"]); assert {m.group(1), m.group(2)} <= cols
        hospital_text = [L for L in deck.layers if L.kind == "TextLayer" and "label_offset" in str(L.kw)][0]
        assert len(hospital_text.data) == 7                                       # general beds: MCH has none
        fields = set(re.findall(r"\{(\w+)\}", deck.tooltip["html"]))
        assert fields <= set(deck.layers[1].data.columns), fields - set(deck.layers[1].data.columns)
        metrics = {c[1][0]: c[1][1] for c in rec.kinds("metric")}
        assert metrics["Hospitals with these beds"] == 7 and metrics["From the register"] == 2 and metrics["Reporting free beds"] == 1
        assert rec.kinds("warning"), "assumed-data warning should show when some hospitals are not from the register"


def test_origins_come_from_the_api_not_a_hardcoded_list():
    with stubs() as rec:
        run()
        origin_boxes = [c for c in rec.kinds("selectbox") if c[1][0] == "Referring facility"]
        assert origin_boxes and origin_boxes[0][1][1] == [o[0] for o in ORIGINS]
    src = open(os.path.join(HERE, "prototype", "dashboard.py")).read()
    assert "Jomsom" not in src and "Besisahar" not in src


def test_recommend_flow_shows_reason_and_posts_selected_values():
    with stubs() as rec:
        run()
        sent = rec.kinds("post")[0][1][1]
        assert sent == dict(need="general", origin=ORIGINS[0][0], strategy="S3")
        ok = rec.kinds("success")[0][1][0]; assert "Suggested first" in ok and "estimated" in ok
        tbl = [c for c in rec.kinds("dataframe") if isinstance(c[1][0], pd.DataFrame) and "Why" in c[1][0].columns]
        assert tbl and "dest" not in tbl[0][1][0].columns


def test_error_paths_do_not_crash():
    with stubs(api_down=True) as rec:
        run(); assert len(rec.kinds("error")) == 2 and not rec.kinds("pydeck_chart")      # map tab and recommend tab each explain it
    with stubs(origins_missing=True) as rec:
        run()
        assert len(rec.kinds("pydeck_chart")) == 1
        assert any("referring places" in str(c).lower() for c in rec.kinds("warning"))
        assert len(rec.kinds("error")) == 1
    with stubs(post_status=422) as rec:
        run(); assert any("bad need" in str(c) for c in rec.kinds("error"))
    with stubs(empty_ranking=True) as rec:
        run(); assert rec.kinds("info") and not rec.kinds("success")


def test_results_tab_lists_figures_and_verdicts():
    with stubs() as rec:
        run()
        imgs = [os.path.basename(c[1][0]) for c in rec.kinds("image")]
        assert "fig6_monsoon_closures.png" in imgs and len(imgs) == len([f for f in os.listdir(os.path.join(HERE, "results", "figures"))])
        assert any(isinstance(c[1][0], pd.DataFrame) and "hypothesis" in c[1][0].columns for c in rec.kinds("dataframe"))


def test_real_requests_module_is_left_intact():
    if REAL_REQUESTS is None:
        pytest.skip("requests not installed")
    g, p = REAL_REQUESTS.get, REAL_REQUESTS.post
    with stubs():
        assert sys.modules["requests"] is REAL_REQUESTS and hasattr(REAL_REQUESTS, "RequestException")
        run()
    assert REAL_REQUESTS.get is g and REAL_REQUESTS.post is p and sys.modules["requests"] is REAL_REQUESTS
