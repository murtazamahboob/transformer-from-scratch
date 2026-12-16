"""Attention heatmap export as a standalone SVG (text-friendly, no binaries)."""


def attention_svg(attn, tokens, title: str = "attention") -> str:
    """attn: (T, T) weights for one head; tokens: list of T strings."""
    t = attn.shape[0]
    cell = 22
    label_w = 90
    w = label_w + t * cell + 10
    h = 40 + t * cell + 30
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="monospace" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#0d1117"/>',
        f'<text x="10" y="22" fill="#e6edf3">{title}</text>',
    ]
    for r in range(t):
        y = 40 + r * cell
        tok = tokens[r].replace("&", "&amp;").replace("<", "&lt;")
        parts.append(f'<text x="6" y="{y + 15}" fill="#e6edf3">{tok!r}</text>')
        for c in range(t):
            v = float(attn[r, c])
            blue = int(30 + 200 * v)
            parts.append(
                f'<rect x="{label_w + c * cell}" y="{y}" width="{cell - 1}" '
                f'height="{cell - 1}" fill="rgb(20,60,{blue})"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts)
