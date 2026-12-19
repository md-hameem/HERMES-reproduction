"""Generate the clean 2-row IEEE TCSVT Figure 1 Draw.io diagram (716x290 px -> 7.16x2.90 in)."""

from __future__ import annotations

import html
import pathlib
import sys

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
TCSVT_DIR = SCRIPTS_DIR.parent
OUT_DRAWIO = TCSVT_DIR / "figures/fig1_lifecycle_overview.drawio"


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _cell(
    cid: str,
    value: str,
    style: str,
    x: float,
    y: float,
    w: float,
    h: float,
    parent: str = "1",
) -> str:
    return (
        f'        <mxCell id="{cid}" value="{_esc(value)}" style="{style}" '
        f'vertex="1" parent="{parent}">\n'
        f'          <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>\n'
        f"        </mxCell>"
    )


def _edge(
    cid: str,
    src: str,
    tgt: str,
    style: str,
    value: str = "",
    points: list[tuple[float, float]] | None = None,
    parent: str = "1",
) -> str:
    pts_xml = ""
    if points:
        arr = "\n".join(f'              <mxPoint x="{px}" y="{py}"/>' for px, py in points)
        pts_xml = f'\n            <Array as="points">\n{arr}\n            </Array>'
    return (
        f'        <mxCell id="{cid}" value="{_esc(value)}" style="{style}" '
        f'edge="1" parent="{parent}" source="{src}" target="{tgt}">\n'
        f'          <mxGeometry relative="1" as="geometry">{pts_xml}</mxGeometry>\n'
        f"        </mxCell>"
    )


def _edge_xy(
    cid: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    style: str,
    parent: str = "1",
) -> str:
    return (
        f'        <mxCell id="{cid}" value="" style="{style}" edge="1" parent="{parent}">\n'
        f'          <mxGeometry relative="1" as="geometry">\n'
        f'            <mxPoint x="{x1}" y="{y1}" as="sourcePoint"/>\n'
        f'            <mxPoint x="{x2}" y="{y2}" as="targetPoint"/>\n'
        f"          </mxGeometry>\n"
        f"        </mxCell>"
    )


def build_drawio_xml() -> str:
    font = "fontFamily=Arial;html=1;"
    cells: list[str] = []

    # Invisible background anchor so Draw.io keeps exact 716x290 framing with balanced padding
    cells.append(
        _cell(
            "bg",
            "",
            "rounded=0;fillColor=none;strokeColor=none;",
            0,
            0,
            716,
            290,
        )
    )

    # -------------------------------------------------------------------------
    # Row 1: Streaming Execution Loop & Persistent GPU State (dashed border)
    # -------------------------------------------------------------------------
    cells.append(
        _cell(
            "r1_box",
            "",
            "rounded=1;arcSize=5;fillColor=#F8FAFC;strokeColor=#2B4C7E;strokeWidth=1.1;dashed=1;dashPattern=6 3;",
            10,
            2,
            702,
            144,
        )
    )
    cells.append(
        _cell(
            "r1_hdr",
            "<b>(a) Streaming Execution Loop &amp; Persistent GPU State</b>",
            f"text;align=left;verticalAlign=middle;spacingLeft=2;fontSize=12;fontColor=#1E293B;{font}",
            16,
            4,
            420,
            18,
        )
    )

    # Left Input card (dotted border)
    cells.append(
        _cell(
            "in_card",
            "<b>Video 0.5 fps</b><br>Chunk f &le; F<br>(t<span style='font-size:10px'>k</span>, Q<span style='font-size:10px'>k</span>)",
            f"rounded=1;arcSize=8;fillColor=#FFFFFF;strokeColor=#475569;strokeWidth=1.1;dashed=1;dashPattern=2 2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            18,
            27,
            92,
            72,
        )
    )

    # 5 Pipeline boxes (solid / dashed dark borders for grayscale legibility)
    # Box 1: Vision Tower
    cells.append(
        _cell(
            "b1",
            "<b>1. Vision Tower</b><br>25a tuple<br>&sigma;<span style='font-size:10px'>cap</span> = 1 drops",
            f"rounded=1;arcSize=8;fillColor=#DCE8F5;strokeColor=#2B4C7E;strokeWidth=1.2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            122,
            27,
            110,
            72,
        )
    )
    # Box 2: Projector
    cells.append(
        _cell(
            "b2",
            "<b>2. Projector</b><br>28a &rarr; a<br>(&Delta; = 27a)",
            f"rounded=1;arcSize=8;fillColor=#DCE8F5;strokeColor=#2B4C7E;strokeWidth=1.2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            242,
            27,
            94,
            72,
        )
    )
    # Box 3: Chunk Prefill
    cells.append(
        _cell(
            "b3",
            "<b>3. Chunk Prefill</b><br>6V(q&minus;1), n<span style='font-size:10px'>vis</span>=1<br>4.57.1: 2Vn",
            f"rounded=1;arcSize=8;fillColor=#FDF1EC;strokeColor=#C4572D;strokeWidth=1.2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            346,
            27,
            114,
            72,
        )
    )
    # Box 4: FIFO & Compaction (dashed border)
    cells.append(
        _cell(
            "b4",
            "<b>4. FIFO &amp; Comp.</b><br>k &gt; r &amp; &ell;<span style='font-size:10px'>pre</span>&minus;1<br>&gt; 31,744 reset",
            f"rounded=1;arcSize=8;fillColor=#FEF6E8;strokeColor=#B86B25;strokeWidth=1.25;dashed=1;dashPattern=4 2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            470,
            27,
            118,
            72,
        )
    )
    # Box 5: QP & 6. QD
    cells.append(
        _cell(
            "b5",
            "<b>5. QP &amp; 6. QD</b><br>16-step cap<br>DynCache",
            f"rounded=1;arcSize=8;fillColor=#EBF6F3;strokeColor=#1F7A68;strokeWidth=1.2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            598,
            27,
            104,
            72,
        )
    )

    # Persistent GPU State strip
    cells.append(
        _cell(
            "pstate",
            "<b>Persistent State:</b>  W  |  Stream KV &kappa;c  |  &rho;(c)  |  RoPE 4d<span style='font-size:10px'>h</span>JP (J = L &rarr; 1 &rarr; 0)  |  4.45 tuple vs. 4.57.1 DynCache",
            f"rounded=1;arcSize=12;fillColor=#FFFFFF;strokeColor=#334155;strokeWidth=1.1;dashed=1;dashPattern=2 2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            122,
            110,
            580,
            28,
        )
    )

    # Row 1 horizontal flow arrows
    arr_st = "endArrow=classic;endFill=1;endSize=5;strokeColor=#334155;strokeWidth=1.15;rounded=0;"
    cells.append(_edge("e_in_1", "in_card", "b1", arr_st))
    cells.append(_edge("e_1_2", "b1", "b2", arr_st))
    cells.append(_edge("e_2_3", "b2", "b3", arr_st))
    cells.append(_edge("e_3_4", "b3", "b4", arr_st))
    cells.append(_edge("e_4_5", "b4", "b5", arr_st))

    # Vertical state tick arrows linking pipeline boxes to Persistent State strip
    tick_st = "startArrow=classic;startFill=1;endArrow=classic;endFill=1;startSize=3;endSize=3;strokeColor=#475569;strokeWidth=0.9;"
    for i, cx in enumerate((177, 289, 403, 529, 650), start=1):
        cells.append(_edge_xy(f"t_s{i}", cx, 99, cx, 110, tick_st))

    # -------------------------------------------------------------------------
    # Row 2: Known-Schedule CPU Predictor & Algorithm 1 Screen (solid border)
    # -------------------------------------------------------------------------
    cells.append(
        _cell(
            "r2_box",
            "",
            "rounded=1;arcSize=5;fillColor=#FFFFFF;strokeColor=#334155;strokeWidth=1.15;",
            10,
            158,
            702,
            128,
        )
    )
    cells.append(
        _cell(
            "r2_hdr",
            "<b>(b) Known-Schedule CPU Predictor &amp; Algorithm 1 Threshold Screen</b>",
            f"text;align=left;verticalAlign=middle;spacingLeft=2;fontSize=12;fontColor=#1E293B;{font}",
            16,
            160,
            510,
            18,
        )
    )

    # Box A: Inputs
    cells.append(
        _cell(
            "p_in",
            "<b>Schedule</b><br>(t<span style='font-size:10px'>k</span>, Q<span style='font-size:10px'>k</span>), Geom.<br>+ frozen &delta;<span style='font-size:10px'>s</span>",
            f"rounded=1;arcSize=8;fillColor=#F8FAFC;strokeColor=#475569;strokeWidth=1.1;dashed=1;dashPattern=2 2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            18,
            191,
            108,
            66,
        )
    )
    # Box B: Replay
    cells.append(
        _cell(
            "p_rep",
            "<b>Eqs. (1)&ndash;(8)</b><br>Replay<br>&lt; 1 ms CPU",
            f"rounded=1;arcSize=8;fillColor=#DCE8F5;strokeColor=#2B4C7E;strokeWidth=1.2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            138,
            191,
            110,
            66,
        )
    )
    # Box C: Stage Max
    cells.append(
        _cell(
            "p_max",
            "<b>Stage Max</b><br>(M&#770;, s&#770;, &Delta;<span style='font-size:10px'>1,2</span>)",
            f"rounded=1;arcSize=8;fillColor=#F4F0F9;strokeColor=#5B4B8A;strokeWidth=1.2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            260,
            191,
            104,
            66,
        )
    )
    # Diamond: M̂ > C_thresh?
    cells.append(
        _cell(
            "p_dia",
            "<b>M&#770; &gt;<br>C<span style='font-size:10px'>thresh</span>?</b>",
            f"rhombus;fillColor=#F4F0F9;strokeColor=#5B4B8A;strokeWidth=1.3;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;{font}",
            378,
            182,
            104,
            74,
        )
    )
    cells.append(
        _cell(
            "p_cth",
            "C<span style='font-size:10px'>thresh</span> &isin; {C<span style='font-size:10px'>pool</span>, C<span style='font-size:10px'>usable</span>}",
            f"text;align=center;verticalAlign=middle;fontSize=11.5;fontColor=#334155;{font}",
            358,
            258,
            144,
            22,
        )
    )

    # Outcome 1: EXCEEDS
    cells.append(
        _cell(
            "o_exc",
            "<b>EXCEEDS THRESHOLD</b><br>Flag s&#770;, M&#770; &gt; C<span style='font-size:10px'>thresh</span>",
            f"rounded=1;arcSize=8;fillColor=#FDF1EC;strokeColor=#C4572D;strokeWidth=1.25;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            518,
            181,
            184,
            44,
        )
    )
    # Outcome 2: BOUNDARY ABSTAIN
    cells.append(
        _cell(
            "o_abs",
            "<b>BOUNDARY ABSTAIN</b><br>No sched. / &le;C<span style='font-size:10px'>thresh</span>; verify GPU",
            f"rounded=1;arcSize=8;fillColor=#EBF6F3;strokeColor=#1F7A68;strokeWidth=1.25;dashed=1;dashPattern=4 2;fontSize=11.5;fontColor=#1E293B;align=center;verticalAlign=middle;spacing=2;{font}",
            518,
            232,
            184,
            44,
        )
    )

    # Outer-left gutter connector from Input card to Row 2 Schedule box (zero text crossing)
    cells.append(
        _edge(
            "e_gut",
            "in_card",
            "p_in",
            "edgeStyle=orthogonalEdgeStyle;endArrow=classic;endFill=1;endSize=5;strokeColor=#475569;strokeWidth=1.1;dashed=1;dashPattern=3 2;exitX=0;exitY=0.5;entryX=0;entryY=0.5;",
            points=[(4, 63), (4, 224)],
        )
    )

    # Row 2 horizontal connectors
    cells.append(_edge("e_pi_pr", "p_in", "p_rep", arr_st))
    cells.append(_edge("e_pr_pm", "p_rep", "p_max", arr_st))
    cells.append(_edge("e_pm_pd", "p_max", "p_dia", arr_st))
    cells.append(
        _edge(
            "e_pd_exc",
            "p_dia",
            "o_exc",
            "edgeStyle=orthogonalEdgeStyle;endArrow=classic;endFill=1;endSize=5;strokeColor=#C4572D;strokeWidth=1.2;exitX=1;exitY=0.32;entryX=0;entryY=0.5;",
            value="Yes",
        )
    )
    cells.append(
        _edge(
            "e_pd_abs",
            "p_dia",
            "o_abs",
            "edgeStyle=orthogonalEdgeStyle;endArrow=classic;endFill=1;endSize=5;strokeColor=#1F7A68;strokeWidth=1.2;exitX=1;exitY=0.72;entryX=0;entryY=0.5;",
            value="No",
        )
    )

    # Small clean Yes/No styling overrides aren't needed; put explicit floating text tags? Wait -
    # inline edge labels in Draw.io default to 11px which could drop below 8pt. Let's replace with explicit 11.5px labels.
    cells[-2] = _edge(
        "e_pd_exc",
        "p_dia",
        "o_exc",
        "edgeStyle=orthogonalEdgeStyle;endArrow=classic;endFill=1;endSize=5;strokeColor=#C4572D;strokeWidth=1.2;exitX=1;exitY=0.30;entryX=0;entryY=0.5;",
    )
    cells[-1] = _edge(
        "e_pd_abs",
        "p_dia",
        "o_abs",
        "edgeStyle=orthogonalEdgeStyle;endArrow=classic;endFill=1;endSize=5;strokeColor=#1F7A68;strokeWidth=1.2;exitX=1;exitY=0.72;entryX=0;entryY=0.5;",
    )
    cells.append(
        _cell(
            "lbl_yes",
            "<b>Yes</b>",
            f"text;align=center;verticalAlign=middle;fontSize=11.5;fontColor=#C4572D;fillColor=#FFFFFF;opacity=90;{font}",
            484,
            184,
            26,
            15,
        )
    )
    cells.append(
        _cell(
            "lbl_no",
            "<b>No</b>",
            f"text;align=center;verticalAlign=middle;fontSize=11.5;fontColor=#1F7A68;fillColor=#FFFFFF;opacity=90;{font}",
            484,
            245,
            24,
            15,
        )
    )

    body = "\n".join(cells)
    return f"""<mxfile host="app.diagrams.net" modified="2026-12-19T08:00:00.000Z" agent="gen_fig1_drawio.py" version="24.0.0" type="device">
  <diagram id="fig1-lifecycle-2row" name="Page-1">
    <mxGraphModel dx="800" dy="400" grid="1" gridSize="2" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="720" pageHeight="294" math="0" shadow="0">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
{body}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""


def main() -> None:
    OUT_DRAWIO.parent.mkdir(parents=True, exist_ok=True)
    OUT_DRAWIO.write_text(build_drawio_xml(), encoding="utf-8")
    print(f"Wrote {OUT_DRAWIO} ({OUT_DRAWIO.stat().st_size} B)")


if __name__ == "__main__":
    main()
