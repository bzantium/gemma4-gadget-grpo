"""The results pipeline on CPU: synthetic episodes -> tables -> AUTO blocks, plus the pass@k math."""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import summary  # noqa: E402


def write_run(d, run, rows):
    p = d / run
    p.mkdir(parents=True)
    with open(p / "episodes.jsonl", "w") as f:
        for goal, s1, s2 in rows:
            turns = [{"success": s1, "stage": "ran"}] + ([] if s1 else [{"success": s2, "stage": "ran"}])
            f.write(json.dumps({"step": 0, "group_id": 0, "goal": goal, "success": max(s1, s2),
                                "reward": float(max(s1, s2)), "turns": turns}) + "\n")


def test_pipeline(tmp_path):
    raw = tmp_path / "v6e8-test"
    goals = [g for g in map(json.loads, open(summary.GOALS))]
    seed = next(g["id"] for g in goals if g.get("seed") == "A5")
    c = next(g["id"] for g in goals if g.get("seed") == "C1")
    # 8 samples per goal: seeds 4 first-try successes and 2 fixed on turn 2; C none, then 1 fixed
    write_run(raw, "eval_base_heldout", [(seed, int(i < 4), int(4 <= i < 6)) for i in range(8)]
              + [(c, 0, int(i == 0)) for i in range(8)])
    tables = {n: f([str(raw)]) for n, f in summary.TABLES.items()}
    head, rows = tables["heldout"]
    seeds = next(r for r in rows if r[1] == "seeds")
    assert seeds[3] == 50.0 and seeds[4] == 75.0 and seeds[-1].startswith("v6e8-test/")
    head, rows = tables["second_turn"]
    seeds = next(r for r in rows if r[1] == "seeds")
    p2 = 1 - math.comb(4, 2) / math.comb(8, 2)  # two fresh first tries
    assert seeds[3] == round(100 * p2, 1) and seeds[4] == round(100 * (0.75 - p2), 1)
    doc = tmp_path / "results.md"
    doc.write_text("x\n<!-- AUTO:heldout -->\nold\n<!-- /AUTO:heldout -->\ny\n")
    summary.DOC = str(doc)
    assert summary.refresh_docs({"heldout": tables["heldout"]}) == ["heldout"]
    text = doc.read_text()
    assert "old" not in text and "| run |" in text and text.startswith("x\n")
    assert summary.refresh_docs({"heldout": tables["heldout"]}) == ["heldout"]
    assert doc.read_text() == text


def test_one_split_run(tmp_path):
    """A quick eval of the near tasks only writes seed rows and no family C rows."""
    raw = tmp_path / "v6e8-small"
    goals = [g for g in map(json.loads, open(summary.GOALS))]
    seed = next(g["id"] for g in goals if g.get("seed") == "A5")
    write_run(raw, "eval_base_heldout", [(seed, int(i < 4), 0) for i in range(8)])
    for name, f in summary.TABLES.items():
        head, rows = f([str(raw)])
        assert all(r[1] != "C" for r in rows if len(r) > 1), name


def test_passk():
    assert summary.passk(8, 0, 2) == 0.0 and summary.passk(8, 8, 1) == 1.0
    assert abs(summary.passk(8, 1, 8) - 1.0) < 1e-12
    assert abs(summary.passk(8, 2, 2) - (1 - 15 / 28)) < 1e-12


def test_table_cells_stay_on_one_row():
    out = summary.md_table(["source", "error", "ms"], [["a", "line1\nline2 | x", 1234.5]])
    assert out.splitlines()[-1] == "| a | line1 line2 \\| x | 1,234.5 |"
