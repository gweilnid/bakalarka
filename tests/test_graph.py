from src.multi_agent.graph import build_graph


def test_graph_compiles():
    graph = build_graph()
    assert graph is not None


def test_graph_has_expected_nodes():
    graph = build_graph()
    node_names = set(graph.nodes.keys())
    expected = {"coordinator", "research", "fact_checker", "analyzer", "critic", "writer"}
    assert expected.issubset(node_names)
