"""Rough page estimate for the milestone body under neurips_2019.sty (no TeX available).

Greedy line breaking with Liberation Serif (Times metrics) at 10pt, 396pt lines (abstract 324pt), 11pt leading.
Vertical skips from the style file: \\section ~30pt incl. heading, \\paragraph 1.5ex + parskip, display ~31pt.
Page 1 budget = 650pt minus the title block (measured from the proposal PDF: ~3.7in with the TA line).
Calibrated on the proposal PDF (predicted 52 lines vs 52 actual on page 3). Compile on Overleaf for the real check.
Usage: uv run --with pillow python project_documents/milestone/estimate_pages.py project_documents/milestone/milestone.tex
"""
import re
import sys

from PIL import ImageFont

REG = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 100)
BOLD = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 100)
PT = 10 / 100  # font loaded at 100px; scale widths to 10pt
LEAD, PARSKIP, EX = 11.0, 5.5, 4.5


def width(word, bold=False):
    return (BOLD if bold else REG).getlength(word) * PT


def clean(s):
    s = re.sub(r"(?m)^\s*%.*$", "", s)
    s = re.sub(r"\\ref\{[^}]*\}", "1", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"\\cite\{([^}]*)\}", lambda m: "[" + ", ".join("12" for _ in m.group(1).split(",")) + "]", s)
    s = re.sub(r"\\(emph|textit|texttt|mathrm)\{([^}]*)\}", r"\2", s)
    s = re.sub(r"\$([^$]*)\$", lambda m: re.sub(r"\\[a-zA-Z]+", "x", m.group(1)).replace("{", "").replace("}", ""), s)
    s = s.replace("``", '"').replace("''", '"').replace("---", "—").replace("--", "–").replace("\\%", "%").replace("~", " ")
    s = s.replace("\\ldots", "...").replace("\\,", "").replace("\\", "")
    return s


def lines(text, w):
    """Greedy fill; **bold** markers toggle the bold font."""
    n, cur, bold = 1, 0.0, False
    space = width(" ")
    for tok in text.split():
        b = bold
        if tok.startswith("<<"):
            bold, b, tok = True, True, tok[2:]
        if tok.endswith(">>"):
            bold, tok = False, tok[:-2]
        wd = width(tok, b)
        if cur == 0:
            cur = wd
        elif cur + space + wd <= w:
            cur += space + wd
        else:
            n, cur = n + 1, wd
    return n


def main():
    t = open(sys.argv[1]).read()
    body = t[t.index(r"\begin{abstract}"):t.index(r"\clearpage")]
    abstract = body[body.index("}") + 1:body.index(r"\end{abstract}")]
    used = 5.4 + 14 + 2.5 + 8 + lines(clean(abstract), 324) * LEAD + 8 + EX * 1  # heading, quote skips, 1ex
    rest = body[body.index(r"\end{abstract}") + len(r"\end{abstract}"):]
    rest = re.sub(r"\\textbf\{([^}]*)\}", r"<<\1>>", rest)
    rest = re.sub(r"\\paragraph\{([^}]*)\}", r"\n\n<<\1>>", rest)
    for block in re.split(r"(\\section\{[^}]*\}|\\begin\{equation\}.*?\\end\{equation\})", rest, flags=re.S):
        if block.startswith("\\section"):
            used += 2 * EX + 14 + 1.5 * EX
        elif block.startswith("\\begin{equation}"):
            used += 10 + 13 + 10
        else:
            for para in re.split(r"\n\s*\n", block):
                txt = clean(para).strip()
                if txt:
                    used += PARSKIP + 1.5 * EX * txt.startswith("<<") + lines(txt, 396) * LEAD
    title_block = 3.8 * 72
    page1 = 650 - title_block
    print(f"abstract+body: {used:.0f}pt; page 1 holds {page1:.0f}pt, page 2 holds 648pt -> "
          f"{'fits' if used <= page1 + 648 else 'OVER'} by {abs(page1 + 648 - used):.0f}pt (~{abs(page1 + 648 - used) / LEAD:.0f} lines)")


if __name__ == "__main__":
    main()
