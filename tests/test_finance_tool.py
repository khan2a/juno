import juno.tools.finance as finance


def test_draw_stock_chart_builds_markdown(monkeypatch):
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1765324800, 1765411200, 1765497600],
                    "indicators": {
                        "quote": [{"close": [100.0, 101.0, 102.0]}],
                    },
                }
            ],
            "error": None,
        }
    }
    monkeypatch.setattr(
        finance,
        "_download_yahoo_chart_json",
        lambda symbol: payload,
    )

    chart = finance.draw_stock_chart("AAPL", days=3)

    assert chart["symbol"] == "AAPL"
    assert "quickchart.io" in chart["chart_url"]
    assert chart["markdown"].startswith("![AAPL close price](")
    assert len(chart["points"]) == 3


def test_draw_stock_chart_rejects_anthropic():
    try:
        finance.draw_stock_chart("anthropic")
    except ValueError as exc:
        assert "not publicly traded" in str(exc)
    else:
        raise AssertionError("Expected ValueError for private company symbol")


def test_draw_stock_chart_normalizes_nasdaq_style_symbol(monkeypatch):
    seen = {}
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1765324800, 1765411200],
                    "indicators": {"quote": [{"close": [100.0, 101.0]}]},
                }
            ],
            "error": None,
        }
    }

    def fake_download(symbol):
        seen["symbol"] = symbol
        return payload

    monkeypatch.setattr(finance, "_download_yahoo_chart_json", fake_download)
    finance.draw_stock_chart("NASDAQ:NVDA", days=2)
    assert seen["symbol"] == "NVDA"


def test_generate_visual_chart_outputs_quickchart():
    visual = finance.generate_visual(
        kind="chart",
        title="Brent spot (2 weeks)",
        labels=["D1", "D2", "D3"],
        series=[{"label": "Brent", "data": [75.1, 76.3, 74.8]}],
        chart_type="line",
    )
    assert visual["kind"] == "chart"
    assert "quickchart.io" in visual["image_url"]
    assert visual["markdown"].startswith("![Brent spot (2 weeks)](")


def test_generate_visual_shape_outputs_svg_data_url():
    visual = finance.generate_visual(
        kind="shape",
        title="Circle",
        shape="circle",
        width=320,
        height=240,
    )
    assert visual["kind"] == "shape"
    assert visual["image_url"].startswith("data:image/svg+xml")
    assert visual["markdown"].startswith("![Circle](")


def test_generate_visual_view_outputs_wireframe():
    visual = finance.generate_visual(kind="view", title="Dashboard view")
    assert visual["kind"] == "view"
    assert visual["image_url"].startswith("data:image/svg+xml")
    assert "Dashboard view" in visual["markdown"]

