"""Road travel times. Default = great-circle x terrain factor (plan s6.2 fallback). Optional real road times from
an OSRM server (OSRM_URL, e.g. a local container loaded with Nepal OSM data) cached in travel_matrix.csv.
Usage:  python prototype/routing.py build   -> writes prototype/travel_matrix.csv (needs OSRM_URL)
The API uses travel_matrix.csv automatically when it exists (or TRAVEL_MATRIX=path)."""
import os, sys, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import requests
from referral_sim_core import ORIGINS
import recommender

MATRIX = os.environ.get("TRAVEL_MATRIX", os.path.join(os.path.dirname(__file__), "travel_matrix.csv"))


def osrm_table(base_url, origins, dests, get=requests.get):
    """origins/dests: [(name, lat, lon)]. Returns {(origin_name, dest_name): hours} from OSRM /table (driving)."""
    pts = origins + dests
    coords = ";".join(f"{p[2]},{p[1]}" for p in pts)
    src = ";".join(map(str, range(len(origins)))); dst = ";".join(map(str, range(len(origins), len(pts))))
    r = get(f"{base_url}/table/v1/driving/{coords}", params=dict(sources=src, destinations=dst, annotations="duration"), timeout=60)
    r.raise_for_status()
    d = r.json()["durations"]
    return {(o[0], t[0]): d[i][j] / 3600.0 for i, o in enumerate(origins) for j, t in enumerate(dests) if d[i][j] is not None}


def load_matrix(path=MATRIX):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return {(r["origin"], r["facility"]): float(r["hours"]) for r in csv.DictReader(f)}


def make_travel_fn(matrix, origin_name_by_xy, name_by_xy):
    """Matrix lookup with fallback to the haversine estimate for any missing pair."""
    def fn(o_xy, d_xy):
        h = matrix.get((origin_name_by_xy.get(o_xy), name_by_xy.get(d_xy)))
        return h if h is not None else recommender.haversine_hours(o_xy, d_xy)
    return fn


if __name__ == "__main__" and sys.argv[1:] == ["build"]:
    import store
    url = os.environ["OSRM_URL"]
    with store.Session() as s:
        dests = [(f.name, f.lat, f.lon) for f in s.query(store.Facility)]
    origins = [(o[0], o[1], o[2]) for o in ORIGINS]
    m = osrm_table(url, origins, dests)
    with open(MATRIX, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["origin", "facility", "hours"])
        for (o, d), h in sorted(m.items()):
            w.writerow([o, d, round(h, 4)])
    print("wrote", MATRIX, len(m), "pairs")
