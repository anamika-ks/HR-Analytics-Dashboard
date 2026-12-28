"""New colours, chart shapes and risk gauge for app.py.

In app.py, just above "# 5. COVER PAGE", add:
    import upgrade
    upgrade.apply(globals())
"""
import html
import math

import plotly.graph_objects as go

CORAL, MINT, SLATE = "#EF5B5B", "#14A38B", "#9A9FB8"
VIOLET, GOLD, INK, MUTED = "#6C63FF", "#FFB547", "#1B1A3A", "#66678A"

CSS = """<style>
.stApp { background:
  radial-gradient(45% 55% at 92% 0%, rgba(108,99,255,.45), transparent 70%),
  radial-gradient(40% 50% at 0% 100%, rgba(239,91,91,.22), transparent 70%), #14132B; }
section[data-testid="stSidebar"] { background:rgba(16,15,36,.85); }
.stApp .grad { background:none; animation:none; color:#FFB547 !important; -webkit-text-fill-color:#FFB547; }
.stage::before { background:radial-gradient(closest-side, rgba(108,99,255,.45), transparent 78%); }
.orb-l ellipse { stroke:#8F88FF; } .orb-r ellipse { stroke:#FF8A80; }
.spark, .pill i { fill:#FFB547; } .pill i { background:#FFB547; }
.stApp button[kind="primary"], .stApp [data-testid="stBaseButton-primary"] { background:#FFB547; }
.stApp button[kind="primary"] p::after { background:#1B1A3A; }
.stApp .kpi.focus { background:linear-gradient(135deg,#6C63FF,#B25BD6); }
[data-testid="stPlotlyChart"], .stApp .card:not(.kpi) { border-radius:22px; }
</style>"""


def apply(app):
    app["st"].markdown(CSS, unsafe_allow_html=True)

    def rate_fig(g, title, horizontal=False, height=340):
        avg = app["overall"]
        if horizontal:
            g = g.sort_values("rate")
        cats = g["g"].astype(str).tolist()
        rates = g["rate"].tolist()
        colors = [CORAL if r > avg + .5 else MINT if r < avg - .5 else SLATE for r in rates]
        labels = [f"{r:.1f}%" for r in rates]
        top = max(max(rates) * 1.2, avg * 1.35)
        counts = g["n"].tolist()
        fig = go.Figure()
        if horizontal:      # lollipop: thin stem and round head
            fig.add_bar(x=rates, y=cats, orientation="h", width=.14, marker_color=colors, hoverinfo="skip")
            fig.add_scatter(x=rates, y=cats, mode="markers+text", text=[f"  {t}" for t in labels],
                            textposition="middle right", marker=dict(size=17, color=colors, line=dict(color="#fff", width=3)),
                            customdata=counts, cliponaxis=False,
                            hovertemplate="%{y}: %{x:.1f}% left<br>%{customdata:,} employees<extra></extra>")
            fig.add_vline(x=avg, line_dash="dot", line_color=INK, line_width=1.2,
                          annotation_text=f"Average {avg:.1f}%", annotation_position="top")
        else:               # rounded columns with a soft fill and solid outline
            fills = [f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:], 16)},.82)" for c in colors]
            fig.add_bar(x=cats, y=rates, width=.56, text=labels, textposition="outside", cliponaxis=False,
                        marker=dict(color=fills, line=dict(color=colors, width=2), cornerradius=18),
                        customdata=counts,
                        hovertemplate="%{x}: %{y:.1f}% left<br>%{customdata:,} employees<extra></extra>")
            fig.add_hline(y=avg, line_dash="dot", line_color=INK, line_width=1.2,
                          annotation_text=f"Average {avg:.1f}%", annotation_position="top left")
        fig = app["style_fig"](fig, height)
        fig.update_layout(title_text=f"<b>{title}</b><br><sup><span style='color:{MUTED}'>Share of employees who left</span></sup>")
        if horizontal:
            fig.update_xaxes(range=[0, top], visible=False)
        else:
            fig.update_yaxes(range=[0, top], visible=False)
        return fig

    def risk_card(prob, name, role, dept):
        label, color, cls = app["band"](prob)
        advice = {"leave": "Consider a retention conversation soon.",
                  "mid": "Worth checking in at the next review.",
                  "stay": "No action needed right now."}[cls]

        def point(p, r=80):
            a = math.pi * p
            return 100 - r * math.cos(a), 100 - r * math.sin(a)

        def arc(a, b, c, w):
            (x1, y1), (x2, y2) = point(a), point(b)
            return (f'<path d="M{x1:.1f} {y1:.1f} A80 80 0 0 1 {x2:.1f} {y2:.1f}" fill="none" '
                    f'stroke="{c}" stroke-width="{w}"/>')

        zones = arc(0, .295, "#CDEDE6", 16) + arc(.305, .495, "#FDE7BF", 16) + arc(.505, 1, "#FAD1D1", 16)
        x, y = point(prob)
        (ax, ay), (bx, by) = point(app["overall"] / 100, 68), point(app["overall"] / 100, 92)
        n, r, d = (html.escape(str(v)) for v in (name, role, dept))
        return (
            f'<div class="risk card rise"><div class="risk-name">{n}</div><div class="risk-role">{r}, {d}</div>'
            f'<span class="badge {cls}">{label}</span><div class="risk-detail">{advice}</div>'
            f'<svg class="gauge" viewBox="0 0 200 122" role="img" aria-label="Risk of leaving {prob:.0%}">{zones}'
            f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{INK}" stroke-width="2"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="{color}" stroke="#fff" stroke-width="4"/>'
            f'<text x="100" y="94" text-anchor="middle" font-size="32" font-weight="700" fill="{INK}">{prob:.0%}</text>'
            f'<text x="100" y="114" text-anchor="middle" font-size="10" fill="{MUTED}">chance of leaving</text></svg>'
            f'<div class="scale">Green is low, amber moderate, red high. The dark tick marks the '
            f'company attrition rate ({app["overall"]:.1f}%).</div></div>')

    app.update(
        rate_fig=rate_fig, risk_card=risk_card, INK=INK, MUTED=MUTED,
        LEAVE=CORAL, TEAL=MINT, GREY=SLATE, STEEL=VIOLET, AMBER="#E59A1F",
        LEGEND=(f'<div class="legend"><span><i style="background:{CORAL}"></i>Higher than company average</span>'
                f'<span><i style="background:{SLATE}"></i>About the same</span>'
                f'<span><i style="background:{MINT}"></i>Lower than company average</span></div>'))