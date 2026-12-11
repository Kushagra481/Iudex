import copy
import pytest

from bench import graphs

NAMES = graphs.GRAPH_NAMES
FAULTS = ["none", "dead_edge", "missing_exit", "strict_reask"]


def test_six_graphs_of_4_to_6_nodes():
    assert len(NAMES) == 6
    for name in NAMES:
        n = len(graphs.build(name, "none", "hinglish", model="m", base_url="https://x", llm_key="k")["nodes"])
        assert 4 <= n <= 6, name


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fault", FAULTS)
def test_validates_with_bolna(name, fault):
    pytest.importorskip("bolna")
    import bench.bolna_env  # noqa: F401
    from bolna.models import GraphAgentConfig

    cfg = graphs.build(name, fault, "hinglish", model="m", base_url="https://x", llm_key="k")
    GraphAgentConfig(**cfg)


def _edges(cfg):
    """(src, edge index) -> (dst, condition); index-stable because faults never reorder edges."""
    return {(n["id"], i): (e["to_node_id"], e["condition"]) for n in cfg["nodes"] for i, e in enumerate(n["edges"])}


def _edge_set(cfg):
    return {(n["id"], e["to_node_id"], e["condition"]) for n in cfg["nodes"] for e in n["edges"]}


def _prompts(cfg):
    return {n["id"]: n["prompt"] for n in cfg["nodes"]}


@pytest.mark.parametrize("name", NAMES)
def test_dead_edge_changes_one_condition_only(name):
    h = graphs.build(name, "none", "hinglish")
    f = graphs.build(name, "dead_edge", "hinglish")
    assert _prompts(h) == _prompts(f)
    he, fe = _edges(h), _edges(f)
    assert he.keys() == fe.keys()
    changed = [k for k in he if he[k] != fe[k]]
    assert len(changed) == 1
    assert {k: v for k, v in h.items() if k != "nodes"} == {k: v for k, v in f.items() if k != "nodes"}


@pytest.mark.parametrize("name", NAMES)
def test_missing_exit_only_removes_exit_edges_from_one_node(name):
    h = graphs.build(name, "none", "hinglish")
    f = graphs.build(name, "missing_exit", "hinglish")
    assert _prompts(h) == _prompts(f)
    he, fe = _edge_set(h), _edge_set(f)
    removed = he - fe
    assert removed and not fe - he
    assert len({src for src, _, _ in removed}) == 1
    assert {cond for _, _, cond in removed} == {graphs.CALLBACK, graphs.REFUSE}
    src = next(iter(removed))[0]
    assert any(e["condition"] not in (graphs.CALLBACK, graphs.REFUSE)
               for n in f["nodes"] if n["id"] == src for e in n["edges"]), "forward path must survive"


@pytest.mark.parametrize("name", NAMES)
def test_strict_reask_changes_one_prompt_only(name):
    h = graphs.build(name, "none", "hinglish")
    f = graphs.build(name, "strict_reask", "hinglish")
    assert _edges(h) == _edges(f)
    hp, fp = _prompts(h), _prompts(f)
    changed = [k for k in hp if hp[k] != fp[k]]
    assert len(changed) == 1
    assert fp[changed[0]].startswith(hp[changed[0]])


def test_healthy_graphs_have_exit_for_callback_and_refusal():
    for name in NAMES:
        cfg = graphs.build(name, "none", "hinglish")
        ids = {n["id"] for n in cfg["nodes"]}
        assert graphs.EXIT_NODES <= ids
        assert any(e["to_node_id"] == "callback" for n in cfg["nodes"] for e in n["edges"])


def test_language_changes_agent_information_only():
    a = graphs.build("kyc_reminder", "none", "hinglish")
    b = graphs.build("kyc_reminder", "none", "tanglish")
    assert a["agent_information"] != b["agent_information"]
    assert a["nodes"] == b["nodes"]


def test_build_returns_fresh_copies():
    a = graphs.build("payment_reminder", "none", "hinglish")
    a["nodes"][0]["prompt"] = "mutated"
    assert graphs.build("payment_reminder", "none", "hinglish")["nodes"][0]["prompt"] != "mutated"


def test_unknown_fault_raises():
    with pytest.raises(ValueError):
        graphs.build("payment_reminder", "bogus", "hinglish")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fault", FAULTS)
def test_function_names_unique_per_node(name, fault):
    for n in graphs.build(name, fault, "hinglish")["nodes"]:
        fns = [e.get("function_name") or f"transition_to_{e['to_node_id']}" for e in n["edges"]]
        assert len(fns) == len(set(fns)), (name, n["id"])
