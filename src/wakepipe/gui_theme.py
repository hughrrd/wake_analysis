"""Presentation helpers for the Streamlit GUI.

Everything here renders HTML/CSS; nothing touches pipeline logic. The CSS
lives in theme.css beside this module and is injected once per page run --
the polling fragment never re-injects it.
"""

from __future__ import annotations

import html
from pathlib import Path

from wakepipe import __version__

_CSS_PATH = Path(__file__).with_name("theme.css")

# Status -> pill kind. Semantic colours only: green = complete/high confidence,
# amber = warning/no-wave, red = failed, accent = running, grey = inert.
_PILL_KIND = {
    "complete": "ok", "high": "ok",
    "running": "accent",
    "failed": "bad",
    "partial": "warn", "low": "warn",
    "pending": "mutedp", "skipped": "mutedp", "none": "mutedp",
}

# Matplotlib rc overrides for figures rendered inside the GUI, applied via
# plt.rc_context so the archival report (generated in the runner process with
# default rc) is untouched.
DARK_RC = {
    "figure.facecolor": "#161920",
    "savefig.facecolor": "#161920",
    "axes.facecolor": "#12151b",
    "axes.edgecolor": "#3a4150",
    "axes.labelcolor": "#c3c9d4",
    "axes.titlecolor": "#e8ebf0",
    "text.color": "#e8ebf0",
    "xtick.color": "#8b93a1",
    "ytick.color": "#8b93a1",
    "grid.color": "#262b35",
    "legend.facecolor": "#1d212a",
    "legend.edgecolor": "#262b35",
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
}

# Colour for cells with no data on dark-mode figures (grey on the archival
# report; muted slate here so it does not glare).
DARK_DROPOUT = "#39404d"

ACCENT_A = "#4da3ff"   # run A / primary series
ACCENT_B = "#e8a13c"   # run B / secondary series


def inject(st) -> None:
    """Inject the theme CSS plus the dynamic version tag in the header bar."""
    css = _CSS_PATH.read_text()
    version_rule = (
        "header[data-testid='stHeader']::after{content:'v" + __version__ + "';}"
    )
    st.markdown(f"<style>{css}\n{version_rule}</style>", unsafe_allow_html=True)


def _esc(value) -> str:
    return html.escape(str(value))


def pill(text: str, kind: str | None = None) -> str:
    """A status pill. `kind` defaults to a lookup on the text itself."""
    k = kind or _PILL_KIND.get(str(text).lower(), "mutedp")
    return f'<span class="wp-pill wp-{k}">{_esc(text)}</span>'


def wave_pill(metrics: dict) -> str:
    """Wave-detection verdict as a pill."""
    if not metrics:
        return pill("no metrics", "mutedp")
    if not metrics.get("has_wave"):
        return pill("no wave", "warn")
    conf = (metrics.get("measurement_confidence")
            or metrics.get("confidence", "?"))
    kind = _PILL_KIND.get(conf, "mutedp")
    return pill(f"wave · {conf}", kind)


def card(label: str, value: str, unit: str = "", sub: str = "") -> str:
    """One metric card. `sub` may carry a pre-rendered pill."""
    unit_html = f'<span class="c-unit">{_esc(unit)}</span>' if unit else ""
    sub_html = f'<div class="c-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="wp-card"><div class="c-label">{_esc(label)}</div>'
        f'<div class="c-value">{_esc(value)}{unit_html}</div>{sub_html}</div>'
    )


def cards(st, items: list[str]) -> None:
    st.markdown(f'<div class="wp-cards">{"".join(items)}</div>',
                unsafe_allow_html=True)


def delta_card(label: str, a: str, b: str, delta: float | None,
               unit: str = "") -> str:
    """Compare-tab card: A -> B with the delta coloured by direction."""
    if delta is None:
        d_html = '<div class="c-delta d-flat">Δ —</div>'
    else:
        cls = "d-up" if delta > 0 else ("d-down" if delta < 0 else "d-flat")
        d_html = f'<div class="c-delta {cls}">Δ {delta:+.4g}{_esc(unit)}</div>'
    return (
        f'<div class="wp-card"><div class="c-label">{_esc(label)}</div>'
        f'<div class="c-value" style="font-size:0.95rem">{_esc(a)} '
        f'<span class="wp-dim">→</span> {_esc(b)}</div>{d_html}</div>'
    )


def stage_tracker(st, stages) -> None:
    """Five-stage pipeline tracker: pending/running/done/failed + elapsed."""
    blocks = []
    for s in stages:
        took = f" · {s.elapsed_s:.1f}s" if s.elapsed_s is not None else ""
        blocks.append(
            f'<div class="wp-stage s-{_esc(s.status)}">'
            f'<div class="s-name">{_esc(s.name)}</div>'
            f'<div class="s-meta">{_esc(s.status)}{took}</div></div>'
        )
    st.markdown(f'<div class="wp-stages">{"".join(blocks)}</div>',
                unsafe_allow_html=True)


def table(st, headers: list[str], rows: list[list[str]],
          num_cols: set[int] = frozenset()) -> None:
    """Styled HTML table: right-aligned monospace numerics, — for absent.

    Cell values beginning with '<span class="wp-' (pills) or '<span class="d-'
    (direction-coloured deltas) are treated as pre-rendered HTML; everything
    else is escaped.
    """
    head = "".join(
        f'<th class="num">{_esc(h)}</th>' if i in num_cols else f"<th>{_esc(h)}</th>"
        for i, h in enumerate(headers)
    )
    body = []
    for row in rows:
        tds = []
        for i, cell in enumerate(row):
            raw = str(cell) if cell is not None else "—"
            trusted = raw.startswith(('<span class="wp-', '<span class="d-'))
            inner = raw if trusted else _esc(raw)
            cls = ' class="num"' if i in num_cols else ""
            tds.append(f"<td{cls}>{inner}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    st.markdown(
        f'<table class="wp-table"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>',
        unsafe_allow_html=True,
    )


def alert(st, text: str, kind: str = "ok") -> None:
    st.markdown(f'<div class="wp-alert a-{kind}">{_esc(text)}</div>',
                unsafe_allow_html=True)


def section(st, text: str) -> None:
    st.markdown(f'<div class="wp-section">{_esc(text)}</div>',
                unsafe_allow_html=True)


def sidebar_stat(st, label: str, value) -> None:
    st.markdown(
        f'<div class="wp-card wp-stat"><div class="c-label">{_esc(label)}</div>'
        f'<div class="c-value">{_esc(value)}</div></div>',
        unsafe_allow_html=True,
    )
