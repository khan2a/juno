"""Visual generation helpers for charts and lightweight diagrams."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import quote
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class PricePoint:
    date: str
    close: float


def _quickchart_url(config: dict, width: int, height: int) -> str:
    return f"https://quickchart.io/chart?width={width}&height={height}&c=" + quote(
        json.dumps(config, separators=(",", ":"))
    )


def _svg_data_url(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg)


def _normalize_symbol(symbol: str) -> str:
    normalized = symbol.strip().upper()
    if ":" in normalized:
        normalized = normalized.split(":", 1)[1]
    normalized = normalized.removesuffix(".US")
    return normalized


def _download_yahoo_chart_json(symbol: str) -> dict:
    url = (
        "https://query2.finance.yahoo.com/v8/finance/chart/"
        f"{symbol}?range=3mo&interval=1d"
    )
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=20) as response:  # nosec B310 - fixed HTTPS URL
        return json.loads(response.read().decode("utf-8", errors="replace"))


def _load_prices(symbol: str, days: int) -> list[PricePoint]:
    if days < 2:
        raise ValueError("days must be at least 2")
    if symbol.strip().lower() == "anthropic":
        raise ValueError(
            "Anthropic is not publicly traded, so no public share-price chart is available."
        )

    symbol_code = _normalize_symbol(symbol)
    payload = _download_yahoo_chart_json(symbol_code)
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Unable to fetch chart data for '{symbol_code}'.")
    result = (chart.get("result") or [{}])[0]
    timestamps = result.get("timestamp") or []
    quotes = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    points: list[PricePoint] = []
    for ts, close in zip(timestamps, closes, strict=False):
        if close is None:
            continue
        date = datetime.fromtimestamp(ts, tz=UTC).date().isoformat()
        points.append(PricePoint(date=date, close=float(close)))
    if len(points) < 2:
        raise ValueError(
            f"No sufficient public price data found for '{symbol}'. "
            "Use a public stock ticker such as AAPL, MSFT, or NVDA."
        )
    return points[-days:]


def _chart_markdown(
    *,
    title: str,
    labels: list[str],
    series: list[dict],
    chart_type: str,
    width: int,
    height: int,
) -> tuple[str, str]:
    if not labels:
        raise ValueError("labels must not be empty for chart generation")
    if not series:
        raise ValueError("series must not be empty for chart generation")
    datasets = []
    for index, item in enumerate(series):
        if not isinstance(item, dict):
            raise TypeError("series items must be objects with label and data")
        values = item.get("data") or item.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError("each series item must include non-empty 'data' list")
        if len(values) != len(labels):
            raise ValueError("each series data list length must match labels length")
        datasets.append(
            {
                "label": item.get("label", f"Series {index + 1}"),
                "data": values,
                "borderColor": item.get("color", "#4f46e5"),
                "backgroundColor": item.get("fill_color", "rgba(79,70,229,0.12)"),
                "pointRadius": item.get("point_radius", 2),
                "tension": item.get("tension", 0.25),
                "fill": item.get("fill", True),
            }
        )
    config = {
        "type": chart_type,
        "data": {"labels": labels, "datasets": datasets},
        "options": {
            "plugins": {
                "legend": {"display": True},
                "title": {"display": True, "text": title},
            },
            "scales": {"x": {"ticks": {"maxTicksLimit": 10}}},
        },
    }
    image_url = _quickchart_url(config, width=width, height=height)
    markdown = f"![{title or 'chart'}]({image_url})"
    return image_url, markdown


def _shape_markdown(
    *,
    shape: str,
    title: str,
    width: int,
    height: int,
    color: str,
) -> tuple[str, str]:
    safe_title = title or shape
    if shape == "circle":
        content = f'<circle cx="{width // 2}" cy="{height // 2}" r="{min(width, height) // 3}" fill="{color}" />'
    elif shape == "triangle":
        content = (
            f'<polygon points="{width // 2},40 40,{height - 40} {width - 40},{height - 40}" '
            f'fill="{color}" />'
        )
    elif shape == "diamond":
        content = (
            f'<polygon points="{width // 2},35 {width - 35},{height // 2} {width // 2},{height - 35} 35,{height // 2}" '
            f'fill="{color}" />'
        )
    else:
        content = f'<rect x="40" y="40" width="{width - 80}" height="{height - 80}" rx="16" fill="{color}" />'
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        '<rect width="100%" height="100%" fill="#0b1020"/>'
        f"{content}"
        f'<text x="{width // 2}" y="{height - 18}" fill="#f8fafc" text-anchor="middle" '
        f'font-size="20" font-family="Arial">{safe_title}</text>'
        "</svg>"
    )
    image_url = _svg_data_url(svg)
    return image_url, f"![{safe_title}]({image_url})"


def _wireframe_markdown(
    *,
    title: str,
    width: int,
    height: int,
) -> tuple[str, str]:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        '<rect width="100%" height="100%" fill="#0b1020"/>'
        f'<rect x="20" y="20" width="{width - 40}" height="60" rx="8" fill="#1e293b" stroke="#64748b"/>'
        f'<rect x="20" y="95" width="{int(width * 0.28)}" height="{height - 145}" rx="8" fill="#111827" stroke="#64748b"/>'
        f'<rect x="{int(width * 0.32)}" y="95" width="{int(width * 0.66) - 20}" height="{height - 145}" rx="8" fill="#111827" stroke="#64748b"/>'
        f'<text x="{width // 2}" y="58" fill="#e2e8f0" text-anchor="middle" font-size="18" font-family="Arial">Header</text>'
        f'<text x="{int(width * 0.16)}" y="{height // 2}" fill="#cbd5e1" text-anchor="middle" font-size="16" font-family="Arial">Sidebar</text>'
        f'<text x="{int(width * 0.65)}" y="{height // 2}" fill="#cbd5e1" text-anchor="middle" font-size="16" font-family="Arial">Main View</text>'
        f'<text x="{width // 2}" y="{height - 12}" fill="#f8fafc" text-anchor="middle" font-size="18" font-family="Arial">{title or "Wireframe"}</text>'
        "</svg>"
    )
    image_url = _svg_data_url(svg)
    return image_url, f"![{title or 'Wireframe'}]({image_url})"


def generate_visual(
    kind: str = "chart",
    title: str = "Generated visual",
    labels: list[str] | None = None,
    series: list[dict] | None = None,
    chart_type: str = "line",
    shape: str = "rectangle",
    color: str = "#4f46e5",
    width: int = 900,
    height: int = 420,
) -> dict:
    """Generate visual output for charts, views, and simple shapes.

    Args:
        kind: One of chart, view, shape.
        title: Caption/title for the image.
        labels: X-axis labels for chart mode.
        series: Series for chart mode. Each item needs data and optional label/color.
        chart_type: Chart type for chart mode (line, bar, pie, etc.).
        shape: Shape for shape mode (rectangle, circle, triangle, diamond).
    """
    normalized_kind = kind.strip().lower()
    if normalized_kind == "chart":
        image_url, markdown = _chart_markdown(
            title=title,
            labels=labels or [],
            series=series or [],
            chart_type=chart_type,
            width=width,
            height=height,
        )
    elif normalized_kind == "view":
        image_url, markdown = _wireframe_markdown(
            title=title,
            width=width,
            height=height,
        )
    elif normalized_kind == "shape":
        image_url, markdown = _shape_markdown(
            shape=shape.strip().lower(),
            title=title,
            width=width,
            height=height,
            color=color,
        )
    else:
        raise ValueError("kind must be one of: chart, view, shape")
    return {
        "kind": normalized_kind,
        "title": title,
        "image_url": image_url,
        "markdown": markdown,
        "generated_at": datetime.now(tz=UTC).isoformat(),
    }


def draw_stock_chart(symbol: str, days: int = 14) -> dict:
    """Fetch recent public stock closes and return a markdown chart image."""
    points = _load_prices(symbol, days)
    labels = [point.date for point in points]
    closes = [point.close for point in points]
    visual = generate_visual(
        kind="chart",
        title=f"{symbol.upper()} close price",
        labels=labels,
        series=[{"label": f"{symbol.upper()} close", "data": closes}],
        chart_type="line",
    )
    latest = points[-1]
    markdown = (
        f"{visual['markdown']}\n\n"
        f"Latest close: `{latest.close:.2f}` on `{latest.date}`."
    )
    return {
        "symbol": symbol.upper(),
        "points": [{"date": p.date, "close": p.close} for p in points],
        "chart_url": visual["image_url"],
        "markdown": markdown,
        "generated_at": visual["generated_at"],
    }
