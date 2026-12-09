"""Load the Gandaki hospital register (xlsx) into the database.

Usage: python prototype/load_register.py path/to/register.xlsx [--obstetric-share 0.10]
The register has no coordinates, so they come from prototype/register_coordinates.csv (fill the blanks).
Staffed beds: operating beds if reported, else licensed x staffed share (parameter P07 in the register).
Obstetric beds are NOT in the register: they are set to --obstetric-share of general beds and labelled ASSUMED.
Rows without coordinates or bed counts are skipped and listed. Writes results/register_vs_assumed_beds.csv."""
import sys, os, csv, argparse
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import openpyxl
import store
from referral_sim_core import DESTS

COORDS = os.path.join(os.path.dirname(__file__), "register_coordinates.csv")


def read_register(xlsx):
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    share = 0.7
    for r in wb["Parameters"].iter_rows(values_only=True):
        if r[0] == "P07" and r[4] is not None:
            share = float(r[4])
    rows = []
    for r in wb["Hospitals"].iter_rows(min_row=4, values_only=True):
        if r[0]:
            rows.append(dict(id=r[0], name=r[1], licensed=r[5], operating=r[7], icu=r[9], status=r[12]))
    return rows, share


def build(rows, share, coords, obs_share, profiles=None):
    out, skipped = [], []
    for h in rows:
        xy = coords.get(h["id"])
        base = h["operating"] if h["operating"] else (h["licensed"] * share if h["licensed"] else None)
        if not xy or base is None:
            skipped.append((h["id"], h["name"], "no coordinates" if not xy else "no bed count")); continue
        g = int(round(base)); icu = int(h["icu"] or 0)
        beds = dict(general=g, icu=icu, obstetric=int(round(g * obs_share)))
        if (profiles or {}).get(h["id"]) == "obstetric_only":      # e.g. Maternal and Child Health Hospital (as in simulator)
            beds = dict(general=0, icu=0, obstetric=g)
        out.append(dict(id=int(h["id"][1:]), name=h["name"], lat=xy[0], lon=xy[1], beds=beds,
                        source=f"register {h['status']}; beds {'reported' if h['operating'] else 'licensed x staffed share'}; "
                               f"obstetric ASSUMED {obs_share:.0%} of general"))
    return out, skipped


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("xlsx"); ap.add_argument("--obstetric-share", type=float, default=0.10)
    a = ap.parse_args()
    rows, share = read_register(a.xlsx)
    with open(COORDS) as f:
        rd = list(csv.DictReader(f))
        coords = {r["id"]: (float(r["lat"]), float(r["lon"])) for r in rd if r["lat"] and r["lon"]}
        profiles = {r["id"]: r["profile"] for r in rd}
    facs, skipped = build(rows, share, coords, a.obstetric_share, profiles)
    store.init()
    with store.Session() as s:
        s.query(store.CapacityUpdate).delete(); s.query(store.Referral).delete(); s.query(store.Facility).delete()
        for f in facs:
            s.add(store.Facility(**f))
        s.commit()
    os.makedirs("results", exist_ok=True)
    with open("results/register_vs_assumed_beds.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["facility", "register_general", "register_icu", "assumed_general", "assumed_icu"])
        for fa in facs:
            m = next((d for d in DESTS if abs(d[1] - fa["lat"]) < 1e-6 and abs(d[2] - fa["lon"]) < 1e-6), None)
            w.writerow([fa["name"], fa["beds"]["general"], fa["beds"]["icu"], m[3][0] if m else "", m[3][1] if m else ""])
    print(f"loaded {len(facs)} facilities; skipped {len(skipped)}:")
    for sk in skipped:
        print("  ", *sk)


if __name__ == "__main__":
    main()
