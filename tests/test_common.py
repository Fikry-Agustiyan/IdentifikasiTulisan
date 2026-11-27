from views.common import topk_chart
from views.theme import BLUE_DEEP, BLUE_PALE, BLUE_SOFT, INK


def test_topk_chart_is_horizontal_with_neo_brutalist_style():
    sample = [
        {"code_name": "D230023", "confidence": 0.90},
        {"code_name": "D230024", "confidence": 0.05},
        {"code_name": "D230025", "confidence": 0.03},
        {"code_name": "D230026", "confidence": 0.015},
        {"code_name": "D230027", "confidence": 0.005},
    ]
    chart = topk_chart(sample).to_dict()
    bars, labels = chart["layer"]
    rows = next(iter(chart["datasets"].values()))

    assert bars["encoding"]["y"]["field"] == "code_name"
    assert bars["encoding"]["y"]["sort"] == "-x"
    assert bars["encoding"]["x"]["field"] == "confidence"
    assert bars["mark"]["stroke"] == INK
    assert bars["mark"]["strokeWidth"] == 1.5
    assert labels["mark"]["type"] == "text"
    assert labels["encoding"]["text"]["field"] == "label"
    assert chart["height"] >= 190
    assert chart["config"]["axis"]["grid"] is False
    assert [row["fill"] for row in rows] == [
        BLUE_SOFT,
        BLUE_PALE,
        BLUE_PALE,
        BLUE_PALE,
        BLUE_PALE,
    ]

    uncertain_chart = topk_chart(sample, is_uncertain=True).to_dict()
    uncertain_rows = next(iter(uncertain_chart["datasets"].values()))
    assert uncertain_rows[0]["fill"] == BLUE_DEEP
