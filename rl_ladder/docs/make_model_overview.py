"""Generate docs/model_overview.svg: our model's bases, terms, and update rules.

    python docs/make_model_overview.py

Every expression matches rl_ladder/models/kernel.py.
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

W, H = 1500, 1150
FONT = "Inter,'Helvetica Neue',Arial,sans-serif"
INK, GRAY, LIGHT, RULE = "#111111", "#555555", "#8a8a8a", "#d9d9d9"


def fmt(s):
    """Escape text; render x_y (α_V, β_C, ...) with a real subscript."""
    return re.sub(r"([αβγ])_([A-Za-z])", r'\1<tspan baseline-shift="sub" font-size="75%">\2</tspan>',
                  escape(s))


def t(x, y, s, size=14, color=INK, weight=400, anchor="start", italic=False):
    style = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}" xml:space="preserve"{style}>{fmt(s)}</text>')


def rect(x, y, w, h, dashed=False, sw=1.4):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="#ffffff" '
            f'stroke="{INK}" stroke-width="{sw}"{dash}/>')


def term_box(x, y, w, h, code, name, rows):
    """Left: code + name. Right: labelled formula rows."""
    out = [rect(x, y, w, h),
           t(x + 22, y + 38, code, 22, INK, 700),
           t(x + 22, y + 62, name, 13, GRAY),
           f'<line x1="{x + 230}" y1="{y + 14}" x2="{x + 230}" y2="{y + h - 14}" stroke="{RULE}"/>']
    ry = y + 30
    for label, formula in rows:
        if label:
            out.append(t(x + 250, ry, label, 12, LIGHT, 600))
        out.append(t(x + 330, ry, formula, 15, INK if label else GRAY, 400, italic=not label))
        ry += 24
    return "\n".join(out)


def arrow(x1, y1, x2, y2, dashed=False, color=INK):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    head = "headgray" if dashed else "head"
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.4"'
            f'{dash} marker-end="url(#{head})"/>')


def main():
    o = []
    o.append(t(40, 46, "Our RL model: one log-odds, built from a learning base plus history terms", 24, INK, 700))
    o.append(t(40, 74, "Notation:  s = stimulus (High / Low)  ·  c = choice (H / L)  ·  r = reward (1 / 0)  ·  "
                       "y = +1 if c = H, −1 if c = L  ·  f = +1 if rewarded, −1 if not", 13.5, GRAY))

    bx, bw, bh, gap = 40, 800, 92, 14
    # Group 1: learning bases.
    g1 = 132
    o.append(t(bx, g1 - 14, "1.  Learning base  —  pick one", 17, INK, 700))
    bases = [
        ("S0", "Stimulus-specific learning", [
            ("adds", "β_Q · [ Q(s, H) − Q(s, L) ]"),
            ("update", "Q(s, c) ← Q(s, c) + α · ( r − Q(s, c) )"),
            ("", "one value per stimulus and action; only the used one changes")]),
        ("A0", "Action reliability (original)", [
            ("adds", "5 · ( m + 2b ),   m = Q(H) if s = High,  −Q(L) if s = Low"),
            ("update", "δ = r − Q(c),   Q(c) ← Q(c) + α · δ"),
            ("", "two values, shared by both stimuli; Collina et al. simple model")]),
        ("B0", "A0 + coupling γ (original)", [
            ("adds", "same as A0"),
            ("update", "A0 update, plus  Q(unchosen) ← Q(unchosen) − γ · α · δ"),
            ("", "Collina et al. choice-history model; γ = 0 gives A0")]),
    ]
    ys = []
    for i, (code, name, rows) in enumerate(bases):
        y = g1 + i * (bh + gap)
        o.append(term_box(bx, y, bw, bh, code, name, rows))
        ys.append(y + bh / 2)

    # Group 2: history terms.
    g2 = g1 + 3 * (bh + gap) + 48
    o.append(t(bx, g2 - 14, "2.  History terms  —  add any combination", 17, INK, 700))
    terms = [
        ("b", "Bias", [
            ("adds", "b   (A0 / B0: inside the base, as 2b)"),
            ("update", "none — a fixed preference for High"),
            ("", "always included")]),
        ("R", "Action value V", [
            ("adds", "β_V · [ V(H) − V(L) ]"),
            ("update", "V(c) ← V(c) + α_V · ( r − V(c) )"),
            ("", "how well each action paid off, ignoring the stimulus")]),
        ("C", "Choice kernel k", [
            ("adds", "β_C · k"),
            ("update", "k ← (1 − α_C) · k + α_C · y"),
            ("", "repeat recent choices, whether or not they were rewarded")]),
        ("F", "Choice × feedback h", [
            ("adds", "β_F · h"),
            ("update", "h ← (1 − α_F) · h + α_F · y · f"),
            ("", "lean toward the recently correct side (= recent stimuli in our task)")]),
    ]
    for i, (code, name, rows) in enumerate(terms):
        y = g2 + i * (bh + gap)
        o.append(term_box(bx, y, bw, bh, code, name, rows))
        ys.append(y + bh / 2)
    last_bottom = g2 + 3 * (bh + gap) + bh

    # Combine and choose.
    mid = (ys[0] + ys[-1]) / 2
    sx, sw, sh = 940, 270, 116
    px, pw = 1270, 200
    o.append(t(sx + sw / 2, mid - sh / 2 - 16, "3.  Combine", 17, INK, 700, "middle"))
    o.append(t(px + pw / 2, mid - sh / 2 - 16, "4.  Choose", 17, INK, 700, "middle"))
    for y in ys:
        o.append(arrow(bx + bw, y, sx - 4, mid))
    o.append(rect(sx, mid - sh / 2, sw, sh))
    o.append(t(sx + sw / 2, mid - 20, "log-odds =", 16, INK, 700, "middle"))
    o.append(t(sx + sw / 2, mid + 6, "base term + b", 15, INK, 400, "middle"))
    o.append(t(sx + sw / 2, mid + 28, "+ R + C + F", 15, INK, 400, "middle"))
    o.append(t(sx + sw / 2, mid + 48, "(unused terms are 0)", 12, LIGHT, 400, "middle"))
    o.append(arrow(sx + sw, mid, px - 4, mid))
    o.append(rect(px, mid - sh / 2, pw, sh))
    o.append(t(px + pw / 2, mid - 8, "P(choose High)", 16, INK, 700, "middle"))
    o.append(t(px + pw / 2, mid + 18, "= σ( log-odds )", 15, INK, 400, "middle"))

    # Feedback loop: states update after every trial.
    fy = last_bottom + 40
    o.append(f'<path d="M{px + pw / 2} {mid + sh / 2} V{fy} H{bx + bw / 2}" fill="none" stroke="{LIGHT}" '
             f'stroke-width="1.4" stroke-dasharray="6 5"/>')
    o.append(arrow(bx + bw / 2, fy, bx + bw / 2, last_bottom + 6, dashed=True, color=LIGHT))
    o.append(t((bx + bw / 2 + px + pw / 2) / 2, fy + 22, "After the choice and reward are observed, "
               "Q, V, k and h update — then the next trial", 13.5, GRAY, 400, "middle"))

    # Baselines and naming.
    by = fy + 76
    o.append(f'<line x1="40" y1="{by - 34}" x2="{W - 40}" y2="{by - 34}" stroke="{RULE}"/>')
    o.append(t(40, by - 8, "Baselines  —  no learning", 17, INK, 700))
    hb = 64
    o.append(rect(40, by + 4, 560, hb))
    o.append(t(62, by + 44, "M1", 22, INK, 700))
    o.append(t(130, by + 32, "Bias only", 13, GRAY))
    o.append(t(130, by + 54, "log-odds = b", 15, INK))
    o.append(rect(620, by + 4, 840, hb))
    o.append(t(642, by + 44, "M2", 22, INK, 700))
    o.append(t(710, by + 32, "Noisy win-stay / lose-shift: follow the rule with probability 1 − ε/2", 13, GRAY))
    o.append(t(710, by + 54, "log-odds = w · y(previous) · f(previous),   w = log[ (1 − ε/2) / (ε/2) ]", 15, INK))
    o.append(t(40, by + hb + 44, "Model names = base + terms, e.g.  S+C,  S+F+C,  S+R+F+C,  A+C,  B+F+C.   "
               "The main experiment uses 18 models: M1, M2, eight S models (all R / C / F combinations), "
               "four A and four B models (C / F combinations).", 13.5, GRAY))

    height = by + hb + 70
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
           f'viewBox="0 0 {W} {height}" font-family="{FONT}">\n'
           '<title>Our RL model: bases, history terms, and update rules</title>\n<defs>'
           f'<marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{INK}"/></marker>'
           f'<marker id="headgray" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{LIGHT}"/></marker></defs>\n'
           '<rect width="100%" height="100%" fill="#ffffff"/>\n' + "\n".join(o) + "\n</svg>\n")
    path = Path(__file__).with_name("model_overview.svg")
    path.write_text(svg, encoding="utf-8")
    print(path, "height", height)


if __name__ == "__main__":
    main()
