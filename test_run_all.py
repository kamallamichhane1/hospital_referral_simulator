import os, sys, glob, re, subprocess, textwrap
import pytest
import run_all
from run_all import Step

HERE = os.path.dirname(os.path.abspath(__file__))


def test_every_step_script_exists_and_names_unique():
    names = [s.name for s in run_all.STEPS]
    assert len(names) == len(set(names))
    for s in run_all.STEPS:
        for cmd in s.cmds:
            assert os.path.exists(os.path.join(HERE, cmd[0])), f"{s.name}: missing script {cmd[0]}"
    assert names[-1] == run_all.ALWAYS_LAST


def test_outputs_are_names_the_scripts_actually_write():
    """Every word of each declared output name must appear in a script of its step (catches typos in the registry)."""
    for s in run_all.STEPS:
        text = " ".join(open(os.path.join(HERE, c[0])).read() for c in s.cmds).lower()
        for o in s.outputs:
            stem = os.path.splitext(os.path.basename(o))[0]
            words = [re.sub(r"[0-9.]+$", "", w) for w in stem.split("_")]       # N168 -> N, load0.5 -> load
            words = [w.lower() for w in words if w and w.lower() != "load"]
            assert all(w in text for w in words), f"{s.name}: {o} not produced by {[c[0] for c in s.cmds]}"


def fake(tmp, **kw):
    return [Step("a", [["a.py"]], ["out_a.txt"], 1), Step("b", [["b.py"]], ["out_b.txt"], 1, slow=True),
            Step("c", [["c.py"]], ["out_c.txt"], 1), Step("make_results", [["m.py"]], ["out_m.txt"], 1)]


def test_select_rules(tmp_path):
    steps = fake(tmp_path); root = str(tmp_path)
    run, _ = run_all.select(steps, root=root); assert [s.name for s in run] == ["a", "b", "c", "make_results"]
    (tmp_path / "out_a.txt").write_text("x"); (tmp_path / "out_m.txt").write_text("x")
    run, sk = run_all.select(steps, root=root)
    assert [s.name for s in run] == ["b", "c", "make_results"]            # a done; tables always rebuilt
    assert dict((s.name, w) for s, w in sk)["a"] == "outputs exist"
    assert [s.name for s in run_all.select(steps, force=True, root=root)[0]] == ["a", "b", "c", "make_results"]
    assert [s.name for s in run_all.select(steps, only=["c"], root=root)[0]] == ["c"]
    assert [s.name for s in run_all.select(steps, start="c", root=root)[0]] == ["c", "make_results"]
    assert "b" not in [s.name for s in run_all.select(steps, skip=["b"], root=root)[0]]
    assert "b" not in [s.name for s in run_all.select(steps, quick=True, root=root)[0]]
    assert [s.name for s in run_all.select(steps, only=["b"], quick=True, root=root)[0]] == ["b"]   # named beats --quick
    with pytest.raises(SystemExit):
        run_all.select(steps, only=["nope"], root=root)


def script(tmp, name, body):
    (tmp / name).write_text(textwrap.dedent(body))


def test_run_steps_stops_at_first_failure(tmp_path):
    script(tmp_path, "a.py", "open('out_a.txt','w').write('1')")
    script(tmp_path, "b.py", "import sys; sys.exit(3)")
    script(tmp_path, "c.py", "open('out_c.txt','w').write('1')")
    res = run_all.run_steps(fake(tmp_path)[:3], root=str(tmp_path))
    assert [(n, st) for n, st, _ in res] == [("a", "ok"), ("b", "FAILED")]
    assert not (tmp_path / "out_c.txt").exists()                          # c never ran


def test_repeat_until_done_for_resumable_scripts(tmp_path):
    script(tmp_path, "r.py", """
        import os
        n = int(open('count').read()) if os.path.exists('count') else 0
        open('count', 'w').write(str(n + 1))
        if n + 1 >= 3: open('out_r.txt', 'w').write('done')
    """)
    st = Step("r", [["r.py"]], ["out_r.txt"], 1, repeat_until_done=10)
    res = run_all.run_steps([st], root=str(tmp_path))
    assert res[0][1] == "ok" and (tmp_path / "count").read_text() == "3"


def test_step_that_exits_zero_but_writes_nothing_is_a_failure(tmp_path):
    script(tmp_path, "a.py", "pass")
    res = run_all.run_steps([Step("a", [["a.py"]], ["out_a.txt"], 1)], root=str(tmp_path))
    assert res[0][1] == "FAILED"


def test_missing_packages_are_reported_before_running(monkeypatch, tmp_path, capsys):
    ghost = [Step("ghost", [["a.py"]], ["out_ghost.txt"], 1, needs=["definitely_not_installed_pkg"])]
    assert run_all.missing_packages(ghost) == {"definitely_not_installed_pkg": ["ghost"]}
    monkeypatch.setattr(run_all, "STEPS", ghost); monkeypatch.setattr(run_all, "HERE", str(tmp_path))
    assert run_all.main(["--no-tests"]) == 2
    assert "definitely_not_installed_pkg" in capsys.readouterr().out


def test_dry_run_and_list_run_nothing(capsys):
    before = set(glob.glob(os.path.join(HERE, "results", "*")))
    assert run_all.main(["--dry-run"]) == 0 and run_all.main(["--list"]) == 0
    assert set(glob.glob(os.path.join(HERE, "results", "*"))) == before
    assert "make_results" in capsys.readouterr().out


def test_force_reaches_scripts_with_their_own_guard(tmp_path):
    script(tmp_path, "g.py", """
        import sys, os
        if os.path.exists('out_g.txt') and '--force' not in sys.argv: sys.exit(0)      # own 'already done' guard
        open('out_g.txt', 'w').write('forced' if '--force' in sys.argv else 'first')
    """)
    st = Step("g", [["g.py"]], ["out_g.txt"], 1, force_flag=["--force"])
    run_all.run_steps([st], root=str(tmp_path)); assert (tmp_path / "out_g.txt").read_text() == "first"
    run_all.run_steps([st], root=str(tmp_path), force=True); assert (tmp_path / "out_g.txt").read_text() == "forced"
    assert [s for s in run_all.STEPS if s.name == "closures"][0].force_flag == ["--force"]
