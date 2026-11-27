from views.common import topk_chart


def test_topk_chart_is_horizontal_with_percentage_labels():
    chart = topk_chart(
        [
            {"code_name": "D230023", "confidence": 0.90},
            {"code_name": "D230024", "confidence": 0.05},
            {"code_name": "D230025", "confidence": 0.03},
            {"code_name": "D230026", "confidence": 0.015},
            {"code_name": "D230027", "confidence": 0.005},
        ]
    ).to_dict()
    bars, labels = chart["layer"]

    assert bars["encoding"]["y"]["field"] == "code_name"
    assert bars["encoding"]["y"]["sort"] == "-x"
    assert bars["encoding"]["x"]["field"] == "confidence"
    assert labels["mark"]["type"] == "text"
    assert labels["encoding"]["text"]["field"] == "label"
    assert chart["height"] >= 190
