import os, sys, glob, datetime as dt, tempfile
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))


def sources():
    return [p for p in glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "prototype", "*.py"))
            if not p.endswith(("test_housekeeping.py",))]


def test_no_deprecated_calls_left_in_source():
    bad = []
    for p in sources():
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if "utcnow" in line and "_utcnow" not in line and "never" not in line.lower() and "old datetime" not in line:
                bad.append(f"{os.path.basename(p)}:{i} utcnow")
            if "on_event(" in line:
                bad.append(f"{os.path.basename(p)}:{i} on_event")
    assert not bad, bad


def test_store_clock_is_naive_utc():
    pytest.importorskip("sqlalchemy")
    sys.path.insert(0, os.path.join(HERE, "prototype"))
    os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/c.db")
    import store, warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        now = store._utcnow()
    ref = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    assert now.tzinfo is None and abs((now - ref).total_seconds()) < 2


def test_api_starts_with_lifespan_and_seeds_facilities():
    pytest.importorskip("fastapi"); pytest.importorskip("sqlalchemy")
    os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/l.db"
    sys.path.insert(0, os.path.join(HERE, "prototype"))
    from fastapi.testclient import TestClient
    import api, warnings
    assert api.app.router.lifespan_context is not None
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*on_event.*")
        with TestClient(api.app) as c:            # entering the context runs the lifespan startup
            assert len(c.get("/facilities").json()) >= 1
