"""Load the simulator's (ASSUMED) 8-hospital network into the database. Replace with the data register later."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from referral_sim_core import DESTS
import store


def seed():
    store.init()
    with store.Session() as s:
        if s.query(store.Facility).count():
            return
        for i, (name, lat, lon, b) in enumerate(DESTS):
            s.add(store.Facility(id=i, name=name, lat=lat, lon=lon,
                                 beds=dict(general=b[0], icu=b[1], obstetric=b[2])))
        s.commit()


if __name__ == "__main__":
    seed(); print("seeded")
