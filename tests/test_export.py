import json

from bench import export

FORBIDDEN = {"fault", "node_trace", "graph", "persona", "model", "seed", "plan_seed", "end", "verdict", "judge"}


def _rows(n):
    return [{"id": f"c-{i:03d}", "graph": "kyc_reminder", "fault": "dead_edge", "persona": "busy",
             "language": "hinglish", "turns": [{"role": "user", "content": "Hello?"},
                                               {"role": "assistant", "content": "Namaste ji"}],
             "node_trace": ["greet"], "model": "m", "seed": 1, "end": "max_turns"} for i in range(n)]


def test_render_transcript():
    assert export.render(_rows(1)[0]["turns"]) == "Caller: Hello?\nAgent: Namaste ji"


def test_tasks_are_blind():
    tasks = export.to_tasks(_rows(5))
    for t in tasks:
        assert set(t) == {"data"}
        assert set(t["data"]) == {"transcript", "call_id"}
        blob = json.dumps(t)
        for word in ("dead_edge", "node_trace", "kyc_reminder", "busy", "greet"):
            assert word not in blob


def test_split_sizes_and_overlap():
    s = export.split(_rows(400), n_main=300, n_double=100, n_pilot=30, seed=1)
    main, double, pilot = s["rater_a"], s["rater_b"], s["pilot"]
    assert len(main) == 300 and len(double) == 100 and len(pilot) == 30
    assert {r["id"] for r in double} <= {r["id"] for r in main}
    assert not {r["id"] for r in pilot} & {r["id"] for r in main}


def test_split_is_shuffled_and_deterministic():
    rows = _rows(400)
    a = export.split(rows, 300, 100, 30, seed=1)
    b = export.split(rows, 300, 100, 30, seed=1)
    assert [r["id"] for r in a["rater_a"]] == [r["id"] for r in b["rater_a"]]
    assert [r["id"] for r in a["rater_a"]][:10] != [r["id"] for r in rows][:10]


def test_import_label_studio_export():
    ls = [{"data": {"call_id": "c-001", "transcript": "x"},
           "annotations": [{"result": [
               {"from_name": "loop", "type": "choices", "value": {"choices": ["1"]}},
               {"from_name": "note", "type": "textarea", "value": {"text": ["agent re-asked date"]}}]}]},
          {"data": {"call_id": "c-002", "transcript": "y"},
           "annotations": [{"was_cancelled": True, "result": []}]}]
    rows = export.labels_from_ls(ls, rater="A")
    assert rows == [{"id": "c-001", "rater": "A", "loop": 1, "note": "agent re-asked date"}]


def test_split_supports_more_raters_on_the_same_overlap():
    s = export.split(_rows(400), 300, 100, 30, seed=1, extra_raters=("B", "C", "D"))
    ids = {k: [r["id"] for r in s[k]] for k in ("rater_b", "rater_c", "rater_d")}
    assert set(ids["rater_b"]) == set(ids["rater_c"]) == set(ids["rater_d"])
    assert ids["rater_b"] != ids["rater_c"]  # each rater sees their own order


def test_caller_clean_text_and_asr_level_never_exported():
    rows = _rows(2)
    for r in rows:
        r.update({"caller_said": ["SECRET-CLEAN"], "asr": "heavy", "caller_model": "gemma"})
    blob = json.dumps(export.to_tasks(rows))
    assert "SECRET-CLEAN" not in blob and "heavy" not in blob and "gemma" not in blob
