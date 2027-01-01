"""Schema-scoped publication policy, independent of capture inventories."""

PUBLISHED_REDUCTION_SCHEMAS: frozenset[str] = frozenset({
    "aten::max.default", "aten::min.default", "aten::prod.default",
})


def expected_publication_schemas() -> dict[str, str]:
    result = {}
    for op in ("max", "min", "prod"):
        labels = [f"rank{rank}" for rank in range(9)]
        labels += ["backward." + suffix for suffix in
                   ("scalar", "ties", "nozero", "onezero", "multizero")]
        labels += (["empty", "graph.nozero", "graph.onezero", "graph.multizero"]
                   if op == "prod" else ["backward.nan"])
        for label in labels:
            result[f"reductions-expansion.{op}.{label}"] = f"aten::{op}.default"
    return result


def record_is_publishable(family: str, name: str, record: dict) -> bool:
    if family == "graph_modes":
        return False
    if family != "reductions":
        return True
    expected = expected_publication_schemas()
    return name in expected and record.get("schema") == expected[name]


def publication_cases(cases: tuple) -> tuple:
    names = [case.name for case in cases]
    if len(names) != len(set(names)):
        raise ValueError("reductions: duplicate registry case")
    by_name = {case.name: case for case in cases}
    expected = expected_publication_schemas()
    for name, schema in expected.items():
        case = by_name.get(name)
        if case is None or case.declaration_id != schema or not case.supported:
            raise ValueError(f"{name}: missing or misclassified publication recipe")
    return tuple(by_name[name] for name in expected)
