"""Generate docs/model_building_blocks.svg: the S/A/B bases and R/C/F modules.

    python docs/make_model_diagram.py
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

W = 1240
FONT = '"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",system-ui,sans-serif'
INK, INK2, MUTED, LINE, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#ffffff"
BASE = ("#2a78d6", "#e8f1fc", "#0d366b")
R = ("#1baf7a", "#e3f5ee", "#0b5a3f")
C = ("#eb6834", "#fdece4", "#8a3511")
F = ("#4a3aa7", "#ebe8f8", "#2e2475")
GRAY = ("#898781", "#f1f0ec", "#3a3936")


def rich(s):
    """Escape text and turn x_y into a subscript tspan (alpha_C -> α with subscript C)."""
    out, pos = [], 0
    for m in re.finditer(r"([αβγ])_([A-Za-z]+)", s):
        out.append(escape(s[pos:m.start()]))
        out.append(f'{m.group(1)}<tspan baseline-shift="sub" font-size="75%">{m.group(2)}</tspan>')
        pos = m.end()
    out.append(escape(s[pos:]))
    return "".join(out)


def text(x, y, s, size=14, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{rich(s)}</text>')


def chip(x, y, label, ok, color):
    fill, ink = (color[1], color[2]) if ok else ("#f1f0ec", MUTED)
    mark = "✓" if ok else "✗"
    w = 14 * len(label) + 34
    return (f'<rect x="{x}" y="{y}" width="{w}" height="24" rx="12" fill="{fill}"/>'
            + text(x + w / 2, y + 17, f"{label} {mark}", 12, ink, 500, "middle")), w


def card(x, y, w, h, color, title, subtitle, sections, chips, visual=None):
    accent, light, dark = color
    parts = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{SURFACE}" '
             f'stroke="{LINE}" stroke-width="1"/>',
             f'<path d="M{x} {y + 14} a14 14 0 0 1 14 -14 h{w - 28} a14 14 0 0 1 14 14 v46 h{-w} z" '
             f'fill="{light}"/>',
             f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{accent}"/>',
             text(x + 22, y + 30, title, 19, dark, 600),
             text(x + 22, y + 51, subtitle, 12.5, dark)]
    cy = y + 88
    if visual:
        parts.append(visual(x + 22, cy - 10))
        cy += 76
    for label, lines in sections:
        parts.append(text(x + 22, cy, label, 12, MUTED, 600))
        cy += 22
        for line in lines:
            parts.append(text(x + 22, cy, line, 14, INK))
            cy += 22
        cy += 8
    cx = x + 22
    for label, ok in chips:
        svg, cw = chip(cx, y + h - 40, label, ok, color)
        parts.append(svg)
        cx += cw + 10
    return "\n".join(parts)


def cell(x, y, w, h, label, color, emph=False):
    fill = color[1] if emph else "#f7f6f2"
    stroke = color[0] if emph else LINE
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"/>'
            + text(x + w / 2, y + h / 2 + 5, label, 13, color[2] if emph else INK2, 500, "middle"))


def s_visual(x, y):
    head = [text(x + 92, y + 8, "选 H", 11, MUTED, 500, "middle"),
            text(x + 172, y + 8, "选 L", 11, MUTED, 500, "middle")]
    rows = []
    for i, (lab, a, b) in enumerate((("听到 High", "Q(High,H)", "Q(High,L)"),
                                     ("听到 Low", "Q(Low,H)", "Q(Low,L)"))):
        yy = y + 14 + i * 24
        rows += [text(x, yy + 16, lab, 11.5, INK2), cell(x + 56, yy, 74, 21, a, BASE, i == 0),
                 cell(x + 136, yy, 74, 21, b, BASE, i == 0)]
    note = text(x + 222, y + 44, "← 两个声音各一本账", 11.5, MUTED)
    return "\n".join(head + rows + [note])


def a_visual(x, y):
    return "\n".join([cell(x, y + 10, 90, 30, "Q(H)", BASE, True),
                      cell(x + 104, y + 10, 90, 30, "Q(L)", BASE, True),
                      text(x + 208, y + 30, "← 不分声音，只有两个数", 11.5, MUTED)])


def b_visual(x, y):
    return "\n".join([cell(x, y + 10, 90, 30, "Q(选的) ↑", BASE, True),
                      cell(x + 104, y + 10, 90, 30, "Q(没选的) ↓", BASE, True),
                      text(x + 208, y + 24, "← 一个涨，另一个", 11.5, MUTED),
                      text(x + 222, y + 40, "按 γ 反向跌", 11.5, MUTED)])


def main():
    out = []
    y = 54
    out.append(text(40, y, "RL 模型的积木：3 种学习底座 + 3 种历史模块", 26, INK, 600))
    out.append(text(40, y + 30, "每个模型 = 选一个底座（S / A / B）+ 任意叠加 R、C、F。"
                    "所有模型共用同一个公式。", 15, INK2))

    # Shared formula banner.
    by = 112
    out.append(f'<rect x="40" y="{by}" width="{W - 80}" height="104" rx="14" fill="#f7f6f2"/>')
    out.append(text(64, by + 32, "每个 trial", 13, MUTED, 600))
    segs = [("logit  =  ", INK), ("[底座项 S/A/B]", BASE[0]), ("  +  b", GRAY[0]),
            ("  +  [R 项]", R[0]), ("  +  [C 项]", C[0]), ("  +  [F 项]", F[0]),
            ("        →        P(选 High) = σ(logit)", INK)]
    spans = "".join(f'<tspan fill="{col}" font-weight="600">{escape(s)}</tspan>' for s, col in segs)
    out.append(f'<text x="64" y="{by + 64}" font-size="21">{spans}</text>')
    out.append(text(64, by + 90, "先用当前的记忆算出概率，看到这次的选择和输赢后，再更新记忆。"
                    "不用的模块 = 权重设为 0，这一项就消失。b 是固定偏好。", 13.5, INK2))

    cw, gap = 373, 20
    xs = [40, 40 + cw + gap, 40 + 2 * (cw + gap)]

    # Bases.
    sy = 262
    out.append(text(40, sy, "① 学习底座（三选一）：鼠怎么学这个任务", 18, BASE[2], 600))
    hb = 424
    bases = [
        ("S   分刺激学习", "stimulus-specific value · 本 thesis 新增", s_visual,
         [("选择时（底座项）", ["β_Q × [ Q(当前声音,H) − Q(当前声音,L) ]"]),
          ("怎么更新", ["只改刚用过的那一格：", "Q ← Q + α × (r − Q)"]),
          ("直觉", ["学的是“这个声音该配哪个方向”。", "学 High 的经验不会转移到 Low。"])],
         [("看声音", True), ("看输赢", True)]),
        ("A   只学方向可靠性", "Collina 等原代码的 simple model（A0）", a_visual,
         [("选择时（底座项）", ["听到 High 看 Q(H)；听到 Low 看 −Q(L)", "logit = 5 × (m + 2b)，温度固定为 5"]),
          ("怎么更新", ["只改选的方向：Q(c) ← Q(c) + α·δ", "δ = r − Q(c)"]),
          ("直觉", ["“声音配哪边”是写死的，", "只学“哪个方向靠谱”。"])],
         [("看声音", True), ("看输赢", True)]),
        ("B   A + 反向耦合 γ", "Collina 等的 choice-history model（原 A+R）", b_visual,
         [("选择时（底座项）", ["和 A 一样"]),
          ("怎么更新", ["选的方向  + α·δ", "没选的方向 − γ·α·δ（反方向）"]),
          ("直觉", ["赢了：更想重复这个方向；输了：更想换边。", "γ = 0 就是 A；γ = 1 完全不看声音。"])],
         [("看声音", True), ("看输赢", True)]),
    ]
    for x, (title, sub, vis, secs, chips) in zip(xs, bases):
        out.append(card(x, sy + 16, cw, hb, BASE, title, sub, secs, chips, vis))

    # Modules.
    my = sy + 16 + hb + 54
    out.append(text(40, my, "② 历史模块（可以叠加）：除了学任务，鼠还受什么影响", 18, INK, 600))
    hm = 372
    modules = [
        (R, "R   动作价值 V", "跟着奖励走 · 不管是哪个声音",
         [("记什么", ["V(H)、V(L)：最近选这边拿到多少奖励"]),
          ("加到 logit", ["+ β_V × [ V(H) − V(L) ]"]),
          ("怎么更新", ["V(选的) ← V + α_V × (r − V)"]),
          ("直觉", ["“最近 H 给的奖励多，就多选 H”。"])],
         [("看声音", False), ("看输赢", True)]),
        (C, "C   选择惯性 k", "Lebedeva 等 PR 模型里的 P（perseveration）",
         [("记什么", ["k ∈ [−1, 1]：最近选择的滑动平均"]),
          ("加到 logit", ["+ β_C × k"]),
          ("怎么更新", ["k ← (1 − α_C)·k + α_C × (选 H +1 / 选 L −1)"]),
          ("直觉", ["“最近老选 H，就继续选 H”，", "输了也照样重复。"])],
         [("看声音", False), ("看输赢", False)]),
        (F, "F   选择 × 反馈历史 h", "Lebedeva 等 PR 模型里的 R",
         [("记什么", ["h ∈ [−1, 1]：(选择 ±1) × (赢 +1 / 输 −1)", "的滑动平均，指向“刚才对的那边”"]),
          ("加到 logit", ["+ β_F × h"]),
          ("怎么更新", ["h ← (1 − α_F)·h + α_F × 选择 × 反馈"]),
          ("⚠ 本任务特有", ["选对必有奖励，所以 h 正好等于", "“最近听到的声音”的历史。"])],
         [("看声音", False), ("看输赢", True)]),
    ]
    for x, (col, title, sub, secs, chips) in zip(xs, modules):
        out.append(card(x, my + 16, cw, hm, col, title, sub, secs, chips))

    # Assembly row.
    fy = my + 16 + hm + 50
    out.append(text(40, fy, "③ 拼起来：模型名 = 底座 + 模块", 18, INK, 600))
    examples = [("S0", "只有 S 底座", BASE), ("S+C", "S + 惯性", C), ("S+R+F+C", "S + 三个模块全开", F),
                ("A0 / B0", "论文的两个原模型", BASE), ("B+F+C", "B + F + C", F),
                ("M1", "只有 b，不学习", GRAY), ("M2", "只看上一次输赢（F 的特例）", GRAY)]
    ex, ey = 40, fy + 18
    for name, desc, col in examples:
        w = 14 * len(desc) + 9 * len(name) + 46
        if ex + w > W - 40:
            ex, ey = 40, ey + 44
        out.append(f'<rect x="{ex}" y="{ey}" width="{w}" height="34" rx="17" fill="{col[1]}"/>')
        out.append(f'<text x="{ex + 16}" y="{ey + 22}" font-size="14"><tspan fill="{col[2]}" '
                   f'font-weight="700">{escape(name)}</tspan><tspan fill="{INK2}">  {escape(desc)}'
                   f'</tspan></text>')
        ex += w + 10
    ny = ey + 64
    out.append(text(40, ny, "主实验共 18 个模型：M1、M2；S 族 8 个（R、C、F 全组合）；"
                    "A 族、B 族各 4 个（C、F 的组合）。", 14, INK2))
    height = ny + 34

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
           f'viewBox="0 0 {W} {height}" font-family=\'{FONT}\'>\n'
           f'<title>RL 模型的积木：S/A/B 底座与 R/C/F 模块</title>\n'
           f'<rect width="100%" height="100%" fill="{SURFACE}"/>\n' + "\n".join(out) + "\n</svg>\n")
    path = Path(__file__).with_name("model_building_blocks.svg")
    path.write_text(svg, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
