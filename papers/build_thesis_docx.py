from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "基于长思维链推理的兴趣预测_论文草稿.md"
OUTPUT = ROOT / "基于长思维链推理的兴趣预测_论文草稿.docx"


IMAGE_RE = re.compile(r"!\[(.*?)\]\((.*?)\)")
INLINE_MATH_RE = re.compile(r"\$([^$]+)\$")
TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$")


def latex_to_word_linear(expr: str) -> str:
    """Convert the limited LaTeX math used in this thesis into Word equation text."""
    text = expr.strip()
    special_cases = {
        r"H=\{h_1,h_2,\dots,h_n\}": "H = {h_1, h_2, ..., h_n}",
        r"C=\{c_1,c_2,\dots,c_m\}": "C = {c_1, c_2, ..., c_m}",
        r"c^\*=\arg\max_{c\in C} P_{\theta}(c \mid H, C)": "c^* = arg max_(c in C) P_theta(c | H, C)",
        r"\mathcal{D}_{raw}\rightarrow\mathcal{D}_{cot}\rightarrow\mathcal{D}_{sft}\rightarrow\mathcal{D}_{dpo}\rightarrow\pi_{\theta}": "D_raw -> D_cot -> D_sft -> D_dpo -> pi_theta",
        r"\mathcal{D}_{raw}": "D_raw",
        r"\mathcal{D}_{cot}": "D_cot",
        r"\mathcal{D}_{sft}": "D_sft",
        r"\mathcal{D}_{dpo}": "D_dpo",
        r"\mathcal{D}_{sft}=\{(x_i,y_i)\}_{i=1}^{N_s},\quad y_i=(R_i,c_i^\*)": "D_sft = {(x_i, y_i)}_(i=1)^(N_s), y_i = (R_i, c_i^*)",
        r"\mathcal{D}_{dpo}=\{(x_i,y_i^+,y_i^-)\}_{i=1}^{N_p}": "D_dpo = {(x_i, y_i^+, y_i^-)}_(i=1)^(N_p)",
        r"R_L": "R_L",
        r"R_S": "R_S",
        r"y=(R,c^\*)": "y = (R, c^*)",
        r"|R_L|>|R_S|,\quad \mathrm{Info}(R_L)\geq \mathrm{Info}(R_S)": "|R_L| > |R_S|, Info(R_L) >= Info(R_S)",
        r"\mathbf{e}_i=\mathrm{Norm}(\mathrm{Enc}(r_i^{1:3}))": "e_i = Norm(Enc(r_i^(1:3)))",
        r"R_i^{1:3}": "R_i^(1:3)",
        r"D_i": "D_i",
        r"\mathbf{e}_i^R=\mathrm{Norm}(\mathrm{Enc}(R_i^{1:3})),\quad \mathbf{e}_i^D=\mathrm{Norm}(\mathrm{Enc}(D_i))": "e_i^R = Norm(Enc(R_i^(1:3))), e_i^D = Norm(Enc(D_i))",
        r"s_i^{pos}=\cos(\mathbf{e}_i^R,\mathbf{e}_i^D)=\frac{(\mathbf{e}_i^R)^\top \mathbf{e}_i^D}{\|\mathbf{e}_i^R\|\|\mathbf{e}_i^D\|}": "s_i^(pos) = cos(e_i^R, e_i^D) = ((e_i^R)^T e_i^D) / (||e_i^R|| ||e_i^D||)",
        r"s_i^{pos}": "s_i^(pos)",
        r"\mathcal{D}_{pos}^{top}=\mathrm{Top}_{n}(\mathcal{D}_{pos},s_i^{pos})": "D_pos^(top) = Top_n(D_pos, s_i^(pos))",
        r"s(i,j)=\cos(\mathbf{e}_i,\mathbf{e}_j)=\frac{\mathbf{e}_i^\top \mathbf{e}_j}{\|\mathbf{e}_i\|\|\mathbf{e}_j\|}": "s(i,j) = cos(e_i, e_j) = (e_i^T e_j) / (||e_i|| ||e_j||)",
        r"\tilde{y}_i^{WR+CD}=(r_j^{1:3}, r_i^4, c_i^\*)": "y_tilde_i^(WR+CD) = (r_j^(1:3), r_i^4, c_i^*)",
        r"\tilde{y}_i^{CR+WD}=(r_i^{1:3}, r_j^4, c_j^\*)": "y_tilde_i^(CR+WD) = (r_i^(1:3), r_j^4, c_j^*)",
        r"\tilde{y}_i^{\mathrm{proc}}": "y_tilde_i^(proc)",
        r"\tilde{y}_i^{\mathrm{dec}}": "y_tilde_i^(dec)",
        r"\tilde{y}_i^{\mathrm{proc}}=(r_j^{1:3}, r_i^4, c_i^\*)": "y_tilde_i^(proc) = (r_j^(1:3), r_i^4, c_i^*)",
        r"\tilde{y}_i^{\mathrm{dec}}=(r_i^{1:3}, r_j^4, c_j^\*)": "y_tilde_i^(dec) = (r_i^(1:3), r_j^4, c_j^*)",
        r"2\times10^{-5}": "2 x 10^(-5)",
        r"\pi_{\mathrm{ref}}": "pi_ref",
        r"\pi_{\theta}": "pi_theta",
        r"\mathcal{L}_{DPO}=-\mathbb{E}_{(x,y^+,y^-)}\left[\log \sigma\left(\beta\left(\log\frac{\pi_{\theta}(y^+|x)}{\pi_{\theta}(y^-|x)}-\log\frac{\pi_{\mathrm{ref}}(y^+|x)}{\pi_{\mathrm{ref}}(y^-|x)}\right)\right)\right]": "L_DPO = -E_(x,y^+,y^-)[log sigma(beta(log((pi_theta(y^+|x))/(pi_theta(y^-|x))) - log((pi_ref(y^+|x))/(pi_ref(y^-|x)))))]",
        r"\sigma(\cdot)": "σ(·)",
        r"\mathcal{M}(\cdot)": "M(·)",
        r"\mathrm{Acc}_{cand}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\mathcal{M}(\hat{c}_i)=c_i^\*\right]": "Acc_cand = (1/N) sum_(i=1)^N 1[M(c_hat_i) = c_i^*]",
        r"\mathrm{Hit}_{in\text{-}pool}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\mathcal{M}(\hat{c}_i)\in C_i\right]": "Hit_(in-pool) = (1/N) sum_(i=1)^N 1[M(c_hat_i) in C_i]",
        r"1\times10^{-5}": "1 x 10^(-5)",
        r"5\times10^{-6}": "5 x 10^(-6)",
        r"1\times10^{-6}": "1 x 10^(-6)",
    }
    if text in special_cases:
        return special_cases[text]

    def read_braced(value: str, start: int) -> tuple[str, int] | None:
        if start >= len(value) or value[start] != "{":
            return None
        depth = 0
        content_start = start + 1
        for idx in range(start, len(value)):
            ch = value[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return value[content_start:idx], idx + 1
        return None

    def replace_frac(value: str) -> str:
        output: list[str] = []
        idx = 0
        while idx < len(value):
            if value.startswith(r"\frac", idx):
                numerator = read_braced(value, idx + 5)
                if numerator:
                    denominator = read_braced(value, numerator[1])
                    if denominator:
                        output.append(f"(({replace_frac(numerator[0])})/({replace_frac(denominator[0])}))")
                        idx = denominator[1]
                        continue
            output.append(value[idx])
            idx += 1
        return "".join(output)

    text = replace_frac(text)
    replacements = {
        r"\mathcal{L}": "L",
        r"\mathcal{D}": "D",
        r"\mathcal{M}": "M",
        r"\mathbb{E}": "E",
        r"\mathbf{e}": "e",
        r"\mathbf{1}": "1",
        r"\mathrm{ref}": "ref",
        r"\mathrm{Info}": "Info",
        r"\mathrm{Norm}": "Norm",
        r"\mathrm{Enc}": "Enc",
        r"\mathrm{Acc}": "Acc",
        r"\mathrm{Hit}": "Hit",
        r"\arg\max": "arg max",
        r"\rightarrow": " -> ",
        r"\left": "",
        r"\right": "",
        r"\log": "log",
        r"\sigma": "σ",
        r"\beta": "beta",
        r"\theta": "theta",
        r"\pi": "pi",
        r"\mid": " | ",
        r"\in": " in ",
        r"\dots": "...",
        r"\geq": " >= ",
        r"\times": " x ",
        r"\quad": "  ",
        r"\cos": "cos",
        r"\top": "^T",
        r"\sum": "sum",
        r"\hat{c}": "c_hat",
        r"\tilde{y}": "y_tilde",
        r"\|": "||",
        r"\*": "*",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"_\{([^{}]+)\}", r"_(\1)", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", text)
    text = text.replace(r"\{", "{").replace(r"\}", "}")
    text = text.replace("{", "").replace("}", "")
    text = text.replace(r"^\\", "^")
    text = text.replace(r"\cdot", "·")
    text = text.replace("^^T", "^T")
    while "||||" in text:
        text = text.replace("||||", "|| ||")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def math_text(parent, text: str):
    if not text:
        return
    mr = OxmlElement("m:r")
    mt = OxmlElement("m:t")
    mt.set(qn("xml:space"), "preserve")
    mt.text = text
    mr.append(mt)
    parent.append(mr)


def _math_container(tag: str, children: list[tuple[str, object]]):
    obj = OxmlElement(tag)
    pr = OxmlElement(f"{tag}Pr")
    obj.append(pr)
    for child_name, child_value in children:
        child = OxmlElement(child_name)
        append_math_piece(child, child_value)
        obj.append(child)
    return obj


def append_math_piece(parent, piece):
    if piece is None:
        return
    if isinstance(piece, str):
        math_text(parent, piece)
        return
    if callable(piece):
        piece(parent)
        return
    kind = piece[0]
    if kind == "sub":
        parent.append(_math_container("m:sSub", [("m:e", piece[1]), ("m:sub", piece[2])]))
    elif kind == "sup":
        parent.append(_math_container("m:sSup", [("m:e", piece[1]), ("m:sup", piece[2])]))
    elif kind == "subsup":
        parent.append(_math_container("m:sSubSup", [("m:e", piece[1]), ("m:sub", piece[2]), ("m:sup", piece[3])]))
    elif kind == "frac":
        parent.append(_math_container("m:f", [("m:num", piece[1]), ("m:den", piece[2])]))
    elif kind == "seq":
        for item in piece[1]:
            append_math_piece(parent, item)


def seq(*items):
    return ("seq", list(items))


def sub(base, script):
    return ("sub", base, script)


def sup(base, script):
    return ("sup", base, script)


def subsup(base, subscript, superscript):
    return ("subsup", base, subscript, superscript)


def frac(num, den):
    return ("frac", num, den)


def build_formula_piece(expr: str):
    text = expr.strip()
    cases = {
        r"H=\{h_1,h_2,\dots,h_n\}": seq("H = {", sub("h", "1"), ", ", sub("h", "2"), ", ..., ", sub("h", "n"), "}"),
        r"C=\{c_1,c_2,\dots,c_m\}": seq("C = {", sub("c", "1"), ", ", sub("c", "2"), ", ..., ", sub("c", "m"), "}"),
        r"c^\*": sup("c", "*"),
        r"c^\*=\arg\max_{c\in C} P_{\theta}(c \mid H, C)": seq(
            sup("c", "*"), " = ", sub("arg max", "c ∈ C"), " ", sub("P", "θ"), "(c | H, C)"
        ),
        r"R": "R",
        r"R_i": sub("R", "i"),
        r"R_i^+": subsup("R", "i", "+"),
        r"R_i^{1:3}": subsup("R", "i", "1:3"),
        r"D_i": sub("D", "i"),
        r"Y=(R,c^\*)": seq("Y = (R, ", sup("c", "*"), ")"),
        r"y=(R,c^\*)": seq("y = (R, ", sup("c", "*"), ")"),
        r"R_L": sub("R", "L"),
        r"R_S": sub("R", "S"),
        r"x=(H,C)": "x = (H, C)",
        r"x_i": sub("x", "i"),
        r"x_i=(H_i,C_i)": seq(sub("x", "i"), " = (", sub("H", "i"), ", ", sub("C", "i"), ")"),
        r"y_i": sub("y", "i"),
        r"y_i=(R_i,c_i^\*)": seq(sub("y", "i"), " = (", sub("R", "i"), ", ", subsup("c", "i", "*"), ")"),
        r"y^+": sup("y", "+"),
        r"y^-": sup("y", "-"),
        r"y_i^+": subsup("y", "i", "+"),
        r"y_i^-": subsup("y", "i", "-"),
        r"y_i^+=(R_i^+,c_i^\*)": seq(subsup("y", "i", "+"), " = (", subsup("R", "i", "+"), ", ", subsup("c", "i", "*"), ")"),
        r"\mathcal{D}_{raw}\rightarrow\mathcal{D}_{cot}\rightarrow\mathcal{D}_{sft}\rightarrow\mathcal{D}_{dpo}\rightarrow\pi_{\theta}": seq(
            sub("D", "raw"), " → ", sub("D", "cot"), " → ", sub("D", "sft"), " → ", sub("D", "pref"), " → ", sub("π", "θ")
        ),
        r"\mathcal{D}_{raw}": sub("D", "raw"),
        r"\mathcal{D}_{cot}": sub("D", "cot"),
        r"\mathcal{D}_{sft}": sub("D", "sft"),
        r"\mathcal{D}_{dpo}": sub("D", "dpo"),
        r"\mathcal{D}_{sft}=\{(x_i,y_i)\}_{i=1}^{N_s},\quad y_i=(R_i,c_i^\*)": seq(
            sub("D", "sft"), " = {(", sub("x", "i"), ", ", sub("y", "i"), ")}",
            subsup("", "i=1", sub("N", "s")), ", ",
            sub("y", "i"), " = (", sub("R", "i"), ", ", subsup("c", "i", "*"), ")"
        ),
        r"\mathcal{D}_{dpo}=\{(x_i,y_i^+,y_i^-)\}_{i=1}^{N_p}": seq(
            sub("τ", "i"), " = (", sub("x", "i"), ", ", subsup("y", "i", "+"), ", ", subsup("y", "i", "-"), "), ",
            sub("D", "pref"), " = {", sub("τ", "i"), "}", subsup("", "i=1", sub("N", "p"))
        ),
        r"y_L=(R_L,c^\*)": seq(sub("y", "L"), " = (", sub("R", "L"), ", ", sup("c", "*"), ")"),
        r"y_S=(R_S,c^\*)": seq(sub("y", "S"), " = (", sub("R", "S"), ", ", sup("c", "*"), ")"),
        r"|R_L|>|R_S|,\quad \mathrm{Info}(R_L)\geq \mathrm{Info}(R_S)": seq("|", sub("R", "L"), "| > |", sub("R", "S"), "|, Info(", sub("R", "L"), ") ≥ Info(", sub("R", "S"), ")"),
        r"|R|": "|R|",
        r"\mathrm{Info}(R)": "Info(R)",
        r"r_i^{1:3}": subsup("r", "i", "1:3"),
        r"r_j^{1:3}": subsup("r", "j", "1:3"),
        r"r_i^4": subsup("r", "i", "4"),
        r"r_j^4": subsup("r", "j", "4"),
        r"c_i^\*": subsup("c", "i", "*"),
        r"c_j^\*": subsup("c", "j", "*"),
        r"\mathbf{e}_i=\mathrm{Norm}(\mathrm{Enc}(r_i^{1:3}))": seq(sub("e", "i"), " = Norm(Enc(", subsup("r", "i", "1:3"), "))"),
        r"s(i,j)=\cos(\mathbf{e}_i,\mathbf{e}_j)=\frac{\mathbf{e}_i^\top \mathbf{e}_j}{\|\mathbf{e}_i\|\|\mathbf{e}_j\|}": seq(
            "s(i,j) = cos(", sub("e", "i"), ", ", sub("e", "j"), ") = ",
            frac(seq(sup(sub("e", "i"), "T"), " ", sub("e", "j")), seq("||", sub("e", "i"), "|| ||", sub("e", "j"), "||"))
        ),
        r"k": "k",
        r"\tilde{y}_i^{WR+CD}=(r_j^{1:3}, r_i^4, c_i^\*)": seq(subsup("ỹ", "i", "WR+CD"), " = (", subsup("r", "j", "1:3"), ", ", subsup("r", "i", "4"), ", ", subsup("c", "i", "*"), ")"),
        r"\tilde{y}_i^{CR+WD}=(r_i^{1:3}, r_j^4, c_j^\*)": seq(subsup("ỹ", "i", "CR+WD"), " = (", subsup("r", "i", "1:3"), ", ", subsup("r", "j", "4"), ", ", subsup("c", "j", "*"), ")"),
        r"\tilde{y}_i^{\mathrm{proc}}": subsup("ỹ", "i", "proc"),
        r"\tilde{y}_i^{\mathrm{dec}}": subsup("ỹ", "i", "dec"),
        r"\tilde{y}_i^{\mathrm{proc}}=(r_j^{1:3}, r_i^4, c_i^\*)": seq(subsup("ỹ", "i", "proc"), " = (", subsup("r", "j", "1:3"), ", ", subsup("r", "i", "4"), ", ", subsup("c", "i", "*"), ")"),
        r"\tilde{y}_i^{\mathrm{dec}}=(r_i^{1:3}, r_j^4, c_j^\*)": seq(subsup("ỹ", "i", "dec"), " = (", subsup("r", "i", "1:3"), ", ", subsup("r", "j", "4"), ", ", subsup("c", "j", "*"), ")"),
        r"2\times10^{-5}": seq("2 × ", sup("10", "-5")),
        r"\pi_{\mathrm{ref}}": sub("π", "ref"),
        r"\pi_{\theta}": sub("π", "θ"),
        r"N_s": sub("N", "s"),
        r"N_p": sub("N", "p"),
        r"C_i": sub("C", "i"),
        r"\mathcal{L}_{DPO}=-\mathbb{E}_{(x,y^+,y^-)}\left[\log \sigma\left(\beta\left(\log\frac{\pi_{\theta}(y^+|x)}{\pi_{\theta}(y^-|x)}-\log\frac{\pi_{\mathrm{ref}}(y^+|x)}{\pi_{\mathrm{ref}}(y^-|x)}\right)\right)\right]": seq(
            sub("L", "DPO"), " = -", sub("𝔼", seq("(x, ", sup("y", "+"), ", ", sup("y", "-"), ")")),
            "[log σ(β(log", frac(seq(sub("π", "θ"), "(", sup("y", "+"), "|x)"), seq(sub("π", "θ"), "(", sup("y", "-"), "|x)")),
            " - log", frac(seq(sub("π", "ref"), "(", sup("y", "+"), "|x)"), seq(sub("π", "ref"), "(", sup("y", "-"), "|x)")), "))]"
        ),
        r"\beta": "β",
        r"N": "N",
        r"\hat{c}_i": sub("ĉ", "i"),
        r"c_i^\*": subsup("c", "i", "*"),
        r"\mathcal{M}(\cdot)": "M(·)",
        r"\mathrm{Acc}_{cand}": sub("Acc", "cand"),
        r"\mathrm{Hit}_{in\text{-}pool}": sub("Hit", "in-pool"),
        r"\mathrm{Acc}_{cand}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\mathcal{M}(\hat{c}_i)=c_i^\*\right]": seq(
            sub("Acc", "cand"), " = ", frac("1", "N"), " ", subsup("Σ", "i=1", "N"), " 1[M(", sub("ĉ", "i"), ") = ", subsup("c", "i", "*"), "]"
        ),
        r"\mathrm{Hit}_{in\text{-}pool}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\mathcal{M}(\hat{c}_i)\in C_i\right]": seq(
            sub("Hit", "in-pool"), " = ", frac("1", "N"), " ", subsup("Σ", "i=1", "N"), " 1[M(", sub("ĉ", "i"), ") ∈ ", sub("C", "i"), "]"
        ),
        r"1\times10^{-5}": seq("1 × ", sup("10", "-5")),
        r"5\times10^{-6}": seq("5 × ", sup("10", "-6")),
        r"1\times10^{-6}": seq("1 × ", sup("10", "-6")),
    }
    return cases.get(text)


def _add_formula_text_run(paragraph, text: str, *, subscript: bool = False, superscript: bool = False):
    if not text:
        return
    # Keep the script visually attached to its base when Word wraps a line.
    if subscript or superscript:
        text = "\ufeff" + text
    run = paragraph.add_run(text)
    set_run_font(run, size=12)
    run.font.subscript = subscript
    run.font.superscript = superscript


def append_formula_piece(paragraph, piece):
    """Render a formula with stable Word text runs instead of fragile custom OMML."""
    if piece is None:
        return
    if isinstance(piece, str):
        _add_formula_text_run(paragraph, piece)
        return
    if callable(piece):
        # Callable OMML builders are not used in the visible-text renderer.
        return
    kind = piece[0]
    if kind == "seq":
        for item in piece[1]:
            append_formula_piece(paragraph, item)
    elif kind == "sub":
        append_formula_piece(paragraph, piece[1])
        append_formula_piece_styled(paragraph, piece[2], subscript=True)
    elif kind == "sup":
        append_formula_piece(paragraph, piece[1])
        append_formula_piece_styled(paragraph, piece[2], superscript=True)
    elif kind == "subsup":
        append_formula_piece(paragraph, piece[1])
        append_formula_piece_styled(paragraph, piece[2], subscript=True)
        append_formula_piece_styled(paragraph, piece[3], superscript=True)
    elif kind == "frac":
        _add_formula_text_run(paragraph, "(")
        append_formula_piece(paragraph, piece[1])
        _add_formula_text_run(paragraph, ") / (")
        append_formula_piece(paragraph, piece[2])
        _add_formula_text_run(paragraph, ")")


def append_formula_piece_styled(paragraph, piece, *, subscript: bool = False, superscript: bool = False):
    if piece is None:
        return
    if isinstance(piece, str):
        _add_formula_text_run(paragraph, piece, subscript=subscript, superscript=superscript)
        return
    if callable(piece):
        return
    kind = piece[0]
    if kind == "seq":
        for item in piece[1]:
            append_formula_piece_styled(paragraph, item, subscript=subscript, superscript=superscript)
    elif kind == "sub":
        append_formula_piece_styled(paragraph, piece[1], subscript=subscript, superscript=superscript)
        append_formula_piece_styled(paragraph, piece[2], subscript=subscript, superscript=superscript)
    elif kind == "sup":
        append_formula_piece_styled(paragraph, piece[1], subscript=subscript, superscript=superscript)
        append_formula_piece_styled(paragraph, piece[2], subscript=subscript, superscript=superscript)
    elif kind == "subsup":
        append_formula_piece_styled(paragraph, piece[1], subscript=subscript, superscript=superscript)
        append_formula_piece_styled(paragraph, piece[2], subscript=subscript, superscript=superscript)
        append_formula_piece_styled(paragraph, piece[3], subscript=subscript, superscript=superscript)
    elif kind == "frac":
        _add_formula_text_run(paragraph, "(", subscript=subscript, superscript=superscript)
        append_formula_piece_styled(paragraph, piece[1], subscript=subscript, superscript=superscript)
        _add_formula_text_run(paragraph, ") / (", subscript=subscript, superscript=superscript)
        append_formula_piece_styled(paragraph, piece[2], subscript=subscript, superscript=superscript)
        _add_formula_text_run(paragraph, ")", subscript=subscript, superscript=superscript)


def limlow(base, lower):
    return ("limlow", base, lower)


def acc(base, mark):
    return ("acc", base, mark)


def build_formula_piece(expr: str):
    """Build editable Word equation pieces for the formulas used in the thesis."""
    y_tilde = acc("y", "~")
    c_hat = acc("c", "^")
    text = expr.strip()
    cases = {
        r"H=\{h_1,h_2,\dots,h_n\}": seq("H = {", sub("h", "1"), ", ", sub("h", "2"), ", ..., ", sub("h", "n"), "}"),
        r"C=\{c_1,c_2,\dots,c_m\}": seq("C = {", sub("c", "1"), ", ", sub("c", "2"), ", ..., ", sub("c", "m"), "}"),
        r"c^\*": sup("c", "*"),
        r"c^\*=\arg\max_{c\in C} P_{\theta}(c \mid H, C)": seq(sup("c", "*"), " = ", limlow("arg max", "c ∈ C"), " ", sub("P", "θ"), "(c | H, C)"),
        r"R": "R",
        r"R_i": sub("R", "i"),
        r"R_i^+": subsup("R", "i", "+"),
        r"R_i^{1:3}": subsup("R", "i", "1:3"),
        r"D_i": sub("D", "i"),
        r"Y=(R,c^\*)": seq("Y = (R, ", sup("c", "*"), ")"),
        r"y=(R,c^\*)": seq("y = (R, ", sup("c", "*"), ")"),
        r"R_L": sub("R", "L"),
        r"R_S": sub("R", "S"),
        r"x=(H,C)": "x = (H, C)",
        r"x_i": sub("x", "i"),
        r"x_i=(H_i,C_i)": seq(sub("x", "i"), " = (", sub("H", "i"), ", ", sub("C", "i"), ")"),
        r"y_i": sub("y", "i"),
        r"y_i=(R_i,c_i^\*)": seq(sub("y", "i"), " = (", sub("R", "i"), ", ", subsup("c", "i", "*"), ")"),
        r"y^+": sup("y", "+"),
        r"y^-": sup("y", "-"),
        r"y_i^+": subsup("y", "i", "+"),
        r"y_i^-": subsup("y", "i", "-"),
        r"y_i^+=(R_i^+,c_i^\*)": seq(subsup("y", "i", "+"), " = (", subsup("R", "i", "+"), ", ", subsup("c", "i", "*"), ")"),
        r"\mathcal{D}_{raw}\rightarrow\mathcal{D}_{cot}\rightarrow\mathcal{D}_{sft}\rightarrow\mathcal{D}_{dpo}\rightarrow\pi_{\theta}": seq(sub("D", "raw"), " → ", sub("D", "cot"), " → ", sub("D", "sft"), " → ", sub("D", "dpo"), " → ", sub("π", "θ")),
        r"\mathcal{D}_{raw}": sub("D", "raw"),
        r"\mathcal{D}_{cot}": sub("D", "cot"),
        r"\mathcal{D}_{sft}": sub("D", "sft"),
        r"\mathcal{D}_{dpo}": sub("D", "dpo"),
        r"\mathcal{D}_{sft}=\{(x_i,y_i)\}_{i=1}^{N_s},\quad y_i=(R_i,c_i^\*)": seq(
            sub("D", "sft"), " = ", subsup(seq("{(", sub("x", "i"), ", ", sub("y", "i"), ")}"), "i=1", sub("N", "s")),
            ", ", sub("y", "i"), " = (", sub("R", "i"), ", ", subsup("c", "i", "*"), ")"
        ),
        r"\mathcal{D}_{dpo}=\{(x_i,y_i^+,y_i^-)\}_{i=1}^{N_p}": seq(
            sub("D", "dpo"), " = ", subsup(seq("{(", sub("x", "i"), ", ", subsup("y", "i", "+"), ", ", subsup("y", "i", "-"), ")}"), "i=1", sub("N", "p"))
        ),
        r"y_L=(R_L,c^\*)": seq(sub("y", "L"), " = (", sub("R", "L"), ", ", sup("c", "*"), ")"),
        r"y_S=(R_S,c^\*)": seq(sub("y", "S"), " = (", sub("R", "S"), ", ", sup("c", "*"), ")"),
        r"|R_L|>|R_S|,\quad \mathrm{Info}(R_L)\geq \mathrm{Info}(R_S)": seq("|", sub("R", "L"), "| > |", sub("R", "S"), "|, Info(", sub("R", "L"), ") ≥ Info(", sub("R", "S"), ")"),
        r"|R|": "|R|",
        r"\mathrm{Info}(R)": "Info(R)",
        r"r_i^{1:3}": subsup("r", "i", "1:3"),
        r"r_j^{1:3}": subsup("r", "j", "1:3"),
        r"r_i^4": subsup("r", "i", "4"),
        r"r_j^4": subsup("r", "j", "4"),
        r"c_i^\*": subsup("c", "i", "*"),
        r"c_j^\*": subsup("c", "j", "*"),
        r"\mathbf{e}_i=\mathrm{Norm}(\mathrm{Enc}(r_i^{1:3}))": seq(sub("e", "i"), " = Norm(Enc(", subsup("r", "i", "1:3"), "))"),
        r"\mathbf{e}_i^R=\mathrm{Norm}(\mathrm{Enc}(R_i^{1:3})),\quad \mathbf{e}_i^D=\mathrm{Norm}(\mathrm{Enc}(D_i))": seq(
            subsup("e", "i", "R"), " = Norm(Enc(", subsup("R", "i", "1:3"), ")), ",
            subsup("e", "i", "D"), " = Norm(Enc(", sub("D", "i"), "))"
        ),
        r"s_i^{pos}=\cos(\mathbf{e}_i^R,\mathbf{e}_i^D)=\frac{(\mathbf{e}_i^R)^\top \mathbf{e}_i^D}{\|\mathbf{e}_i^R\|\|\mathbf{e}_i^D\|}": seq(
            subsup("s", "i", "pos"), " = cos(", subsup("e", "i", "R"), ", ", subsup("e", "i", "D"), ") = ",
            frac(seq(sup(seq("(", subsup("e", "i", "R"), ")"), "T"), " ", subsup("e", "i", "D")), seq("||", subsup("e", "i", "R"), "|| ||", subsup("e", "i", "D"), "||"))
        ),
        r"s_i^{pos}": subsup("s", "i", "pos"),
        r"\mathcal{D}_{pos}^{top}=\mathrm{Top}_{n}(\mathcal{D}_{pos},s_i^{pos})": seq(
            subsup("D", "pos", "top"), " = ", sub("Top", "n"), "(", sub("D", "pos"), ", ", subsup("s", "i", "pos"), ")"
        ),
        r"s(i,j)=\cos(\mathbf{e}_i,\mathbf{e}_j)=\frac{\mathbf{e}_i^\top \mathbf{e}_j}{\|\mathbf{e}_i\|\|\mathbf{e}_j\|}": seq("s(i,j) = cos(", sub("e", "i"), ", ", sub("e", "j"), ") = ", frac(seq(sup(sub("e", "i"), "T"), " ", sub("e", "j")), seq("||", sub("e", "i"), "|| ||", sub("e", "j"), "||"))),
        r"k": "k",
        r"\tilde{y}_i^{WR+CD}=(r_j^{1:3}, r_i^4, c_i^\*)": seq(subsup(y_tilde, "i", "WR+CD"), " = (", subsup("r", "j", "1:3"), ", ", subsup("r", "i", "4"), ", ", subsup("c", "i", "*"), ")"),
        r"\tilde{y}_i^{CR+WD}=(r_i^{1:3}, r_j^4, c_j^\*)": seq(subsup(y_tilde, "i", "CR+WD"), " = (", subsup("r", "i", "1:3"), ", ", subsup("r", "j", "4"), ", ", subsup("c", "j", "*"), ")"),
        r"\tilde{y}_i^{\mathrm{proc}}": subsup(y_tilde, "i", "proc"),
        r"\tilde{y}_i^{\mathrm{dec}}": subsup(y_tilde, "i", "dec"),
        r"\tilde{y}_i^{\mathrm{proc}}=(r_j^{1:3}, r_i^4, c_i^\*)": seq(subsup(y_tilde, "i", "proc"), " = (", subsup("r", "j", "1:3"), ", ", subsup("r", "i", "4"), ", ", subsup("c", "i", "*"), ")"),
        r"\tilde{y}_i^{\mathrm{dec}}=(r_i^{1:3}, r_j^4, c_j^\*)": seq(subsup(y_tilde, "i", "dec"), " = (", subsup("r", "i", "1:3"), ", ", subsup("r", "j", "4"), ", ", subsup("c", "j", "*"), ")"),
        r"2\times10^{-5}": seq("2 × ", sup("10", "-5")),
        r"\pi_{\mathrm{ref}}": sub("π", "ref"),
        r"\pi_{\theta}": sub("π", "θ"),
        r"N_s": sub("N", "s"),
        r"N_p": sub("N", "p"),
        r"C_i": sub("C", "i"),
        r"\mathcal{L}_{DPO}=-\mathbb{E}_{(x,y^+,y^-)}\left[\log \sigma\left(\beta\left(\log\frac{\pi_{\theta}(y^+|x)}{\pi_{\theta}(y^-|x)}-\log\frac{\pi_{\mathrm{ref}}(y^+|x)}{\pi_{\mathrm{ref}}(y^-|x)}\right)\right)\right]": seq(
            sub("L", "DPO"), " = -", sub("E", seq("(x, ", sup("y", "+"), ", ", sup("y", "-"), ")")),
            "[log σ(β(log", frac(seq(sub("π", "θ"), "(", sup("y", "+"), "|x)"), seq(sub("π", "θ"), "(", sup("y", "-"), "|x)")),
            " - log", frac(seq(sub("π", "ref"), "(", sup("y", "+"), "|x)"), seq(sub("π", "ref"), "(", sup("y", "-"), "|x)")), "))]"
        ),
        r"\beta": "β",
        r"N": "N",
        r"\hat{c}_i": sub(c_hat, "i"),
        r"\mathcal{M}(\cdot)": "M(·)",
        r"\mathrm{Acc}_{cand}": sub("Acc", "cand"),
        r"\mathrm{Hit}_{in\text{-}pool}": sub("Hit", "in-pool"),
        r"\mathrm{Acc}_{cand}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\mathcal{M}(\hat{c}_i)=c_i^\*\right]": seq(sub("Acc", "cand"), " = ", frac("1", "N"), " ", subsup("∑", "i=1", "N"), " 1[M(", sub(c_hat, "i"), ") = ", subsup("c", "i", "*"), "]"),
        r"\mathrm{Hit}_{in\text{-}pool}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\mathcal{M}(\hat{c}_i)\in C_i\right]": seq(sub("Hit", "in-pool"), " = ", frac("1", "N"), " ", subsup("∑", "i=1", "N"), " 1[M(", sub(c_hat, "i"), ") ∈ ", sub("C", "i"), "]"),
        r"1\times10^{-5}": seq("1 × ", sup("10", "-5")),
        r"5\times10^{-6}": seq("5 × ", sup("10", "-6")),
        r"1\times10^{-6}": seq("1 × ", sup("10", "-6")),
    }
    return cases.get(text)


def append_math_piece(parent, piece):
    if piece is None:
        return
    if isinstance(piece, str):
        math_text(parent, piece)
        return
    if callable(piece):
        piece(parent)
        return

    kind = piece[0]
    if kind == "seq":
        for item in piece[1]:
            append_math_piece(parent, item)
    elif kind == "sub":
        parent.append(_math_container("m:sSub", [("m:e", piece[1]), ("m:sub", piece[2])]))
    elif kind == "sup":
        parent.append(_math_container("m:sSup", [("m:e", piece[1]), ("m:sup", piece[2])]))
    elif kind == "subsup":
        parent.append(_math_container("m:sSubSup", [("m:e", piece[1]), ("m:sub", piece[2]), ("m:sup", piece[3])]))
    elif kind == "frac":
        parent.append(_math_container("m:f", [("m:num", piece[1]), ("m:den", piece[2])]))
    elif kind == "limlow":
        parent.append(_math_container("m:limLow", [("m:e", piece[1]), ("m:lim", piece[2])]))
    elif kind == "acc":
        obj = OxmlElement("m:acc")
        pr = OxmlElement("m:accPr")
        char = OxmlElement("m:chr")
        char.set(qn("m:val"), piece[2])
        pr.append(char)
        obj.append(pr)
        base = OxmlElement("m:e")
        append_math_piece(base, piece[1])
        obj.append(base)
        parent.append(obj)


def make_omath(expr: str):
    omath = OxmlElement("m:oMath")
    piece = build_formula_piece(expr)
    if piece is None:
        math_text(omath, latex_to_word_linear(expr))
    else:
        append_math_piece(omath, piece)
    return omath


def add_math_run(paragraph, expr: str):
    paragraph._p.append(make_omath(expr))


def add_runs_with_inline_math(paragraph, text: str):
    pos = 0
    for match in INLINE_MATH_RE.finditer(text):
        before = text[pos:match.start()]
        if before:
            run = paragraph.add_run(before)
            set_run_font(run, size=12)
        add_math_run(paragraph, match.group(1))
        pos = match.end()
    rest = text[pos:]
    if rest:
        run = paragraph.add_run(rest)
        set_run_font(run, size=12)


def set_run_font(run, east_asia: str = "宋体", latin: str = "Times New Roman", size: float | None = None, bold: bool | None = None):
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    rfonts.set(qn("w:eastAsia"), east_asia)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_paragraph_defaults(paragraph, indent: bool = True, line_spacing: float = 1.5):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(0)
    fmt.line_spacing = line_spacing
    if indent:
        fmt.first_line_indent = Cm(0.74)
    else:
        fmt.first_line_indent = Cm(0)


def add_field(paragraph, instruction: str):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_text = OxmlElement("w:t")
    fld_text.text = ""
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_text)
    run._r.append(fld_end)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run("第 ")
    add_field(paragraph, "PAGE")
    paragraph.add_run(" 页")
    for run in paragraph.runs:
        set_run_font(run, size=10.5)


def init_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    for name, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12), ("Heading 4", 11)]:
        s = doc.styles[name]
        s.font.name = "Times New Roman"
        s.font.size = Pt(size)
        s.font.bold = True
        s._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    footer_para = section.footer.paragraphs[0]
    add_page_number(footer_para)
    return doc


def add_title_page(doc: Document, title: str, meta_lines: list[str]):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(80)
    run = p.add_run(title)
    set_run_font(run, east_asia="黑体", size=22, bold=True)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line in meta_lines:
        r = p2.add_run(line + "\n")
        set_run_font(r, size=14)

    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p3.paragraph_format.space_before = Pt(140)
    r = p3.add_run("学位论文草稿")
    set_run_font(r, east_asia="黑体", size=18, bold=True)

    doc.add_page_break()


def add_toc(doc: Document):
    p = doc.add_paragraph()
    p.style = doc.styles["Heading 1"]
    r = p.add_run("目录")
    set_run_font(r, east_asia="黑体", size=16, bold=True)

    p2 = doc.add_paragraph()
    add_field(p2, r'TOC \\o "1-4" \\h \\z \\u')
    set_paragraph_defaults(p2, indent=False)
    note = doc.add_paragraph("提示：如目录页码未自动显示，可在 Word 中全选后按 F9 更新域。")
    set_paragraph_defaults(note, indent=False)
    for run in note.runs:
        set_run_font(run, size=10.5)
    doc.add_page_break()


def add_body_paragraph(doc: Document, text: str):
    p = doc.add_paragraph()
    set_paragraph_defaults(p, indent=not text.startswith("["))
    add_runs_with_inline_math(p, text)


def add_math_paragraph(doc: Document, expr: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_defaults(p, indent=False)
    raw_expr = expr.strip().strip("$")
    math_para = OxmlElement("m:oMathPara")
    math_para_pr = OxmlElement("m:oMathParaPr")
    jc = OxmlElement("m:jc")
    jc.set(qn("m:val"), "center")
    math_para_pr.append(jc)
    math_para.append(math_para_pr)
    math_para.append(make_omath(raw_expr))
    p._p.append(math_para)


def _set_table_width(table, width_inches: float):
    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag == qn("w:tblW"):
            tbl_pr.remove(child)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(int(width_inches * 1440)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)


def _set_table_grid(table, widths_inches: list[float]):
    tbl_grid = table._tbl.tblGrid
    if tbl_grid is None:
        tbl_grid = OxmlElement("w:tblGrid")
        table._tbl.insert(1, tbl_grid)
    for child in list(tbl_grid):
        tbl_grid.remove(child)
    for width in widths_inches:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(int(width * 1440)))
        tbl_grid.append(grid_col)


def _set_cell_width(cell, width_inches: float):
    cell.width = Inches(width_inches)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_inches * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def _remove_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        node = borders.find(qn(tag))
        if node is None:
            node = OxmlElement(tag)
            borders.append(node)
        node.set(qn("w:val"), "nil")


def add_numbered_math_paragraph(doc: Document, expr: str, number: str):
    p = doc.add_paragraph()
    set_paragraph_defaults(p, indent=False, line_spacing=1.15)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(7.8), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.6), WD_TAB_ALIGNMENT.RIGHT)
    raw_expr = expr.strip().strip("$")
    p.add_run("\t")
    p._p.append(make_omath(raw_expr))
    run = p.add_run(f"\t{number}")
    set_run_font(run, size=12)


def add_bullet(doc: Document, text: str):
    p = doc.add_paragraph(style="List Bullet")
    set_paragraph_defaults(p, indent=False)
    run = p.add_run(text)
    set_run_font(run, size=12)


def add_heading(doc: Document, level: int, text: str):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_run_font(run, east_asia="黑体", size={1: 16, 2: 14, 3: 12, 4: 11}[level], bold=True)


def add_image(doc: Document, caption: str, rel_path: str):
    image_path = (ROOT / rel_path).resolve()
    if not image_path.exists():
        add_body_paragraph(doc, f"[缺失图片] {caption}: {image_path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(5.8))

    if image_path.name.startswith("table5_"):
        return

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_defaults(cp, indent=False, line_spacing=1.2)
    r = cp.add_run(caption)
    set_run_font(r, size=10.5)


def _split_md_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def add_markdown_table(doc: Document, table_lines: list[str]):
    rows = [_split_md_table_row(line) for line in table_lines if not TABLE_SEP_RE.match(line.strip())]
    if not rows:
        return
    col_count = max(len(row) for row in rows)
    table = doc.add_table(rows=0, cols=col_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    table.style = "Table Grid"

    header_text = " ".join(rows[0]) if rows else ""
    if col_count == 4 and "负样本设计" in header_text:
        col_widths = [2.45, 1.0, 1.0, 1.1]
    elif col_count == 4:
        col_widths = [1.35, 2.15, 0.95, 0.95]
    else:
        col_widths = [6.2 / max(col_count, 1)] * col_count
    col_widths = col_widths[:col_count]
    total_width = sum(col_widths)

    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag == qn("w:tblW"):
            tbl_pr.remove(child)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(int(total_width * 1440)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)
    tbl_grid = table._tbl.tblGrid
    if tbl_grid is None:
        tbl_grid = OxmlElement("w:tblGrid")
        table._tbl.insert(1, tbl_grid)
    for child in list(tbl_grid):
        tbl_grid.remove(child)
    for width in col_widths:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(int(width * 1440)))
        tbl_grid.append(grid_col)
    for col_idx, width in enumerate(col_widths):
        table.columns[col_idx].width = Inches(width)

    for row_idx, row_values in enumerate(rows):
        row = table.add_row()
        for col_idx in range(col_count):
            cell = row.cells[col_idx]
            if col_idx < len(col_widths):
                cell.width = Inches(col_widths[col_idx])
                tc_pr = cell._tc.get_or_add_tcPr()
                tc_w = tc_pr.first_child_found_in("w:tcW")
                if tc_w is None:
                    tc_w = OxmlElement("w:tcW")
                    tc_pr.append(tc_w)
                tc_w.set(qn("w:w"), str(int(col_widths[col_idx] * 1440)))
                tc_w.set(qn("w:type"), "dxa")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            value = row_values[col_idx] if col_idx < len(row_values) else ""
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER if row_idx == 0 or len(value) <= 12 else WD_ALIGN_PARAGRAPH.LEFT
            set_paragraph_defaults(para, indent=False, line_spacing=1.15)
            add_runs_with_inline_math(para, value)
            for run in para.runs:
                set_run_font(run, size=9.5, bold=(row_idx == 0))

    doc.add_paragraph()


def parse_source():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    title = ""
    meta: list[str] = []
    body_start = 0
    for idx, line in enumerate(lines):
        if line.startswith("# "):
            title = line[2:].strip()
            body_start = idx + 1
            break
    for idx in range(body_start, len(lines)):
        line = lines[idx].strip()
        if not line:
            body_start = idx + 1
            break
        meta.append(line)
    return title, meta, lines[body_start:]


def build():
    title, meta, body_lines = parse_source()
    doc = init_document()
    add_title_page(doc, title, meta)
    add_toc(doc)

    paragraph_buffer: list[str] = []
    table_buffer: list[str] = []
    current_chapter = 0
    equation_counts: dict[int, int] = {}

    def flush():
        nonlocal paragraph_buffer
        if paragraph_buffer:
            text = " ".join(x.strip() for x in paragraph_buffer if x.strip())
            if text:
                add_body_paragraph(doc, text)
        paragraph_buffer = []

    def flush_table():
        nonlocal table_buffer
        if table_buffer:
            add_markdown_table(doc, table_buffer)
        table_buffer = []

    for raw in body_lines:
        line = raw.rstrip()
        stripped = line.strip()

        if not stripped:
            flush()
            flush_table()
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush()
            table_buffer.append(stripped)
            continue

        flush_table()

        img_match = IMAGE_RE.fullmatch(stripped)
        if img_match:
            flush()
            caption, rel_path = img_match.groups()
            add_image(doc, caption, rel_path)
            continue

        if stripped.startswith("# "):
            flush()
            heading_text = stripped[2:].strip()
            chapter_match = re.match(r"\s*第\s*(\d+)\s*章", heading_text)
            if chapter_match:
                current_chapter = int(chapter_match.group(1))
                equation_counts.setdefault(current_chapter, 0)
            add_heading(doc, 1, heading_text)
            continue
        if stripped.startswith("## "):
            flush()
            heading_text = stripped[3:].strip()
            chapter_match = re.match(r"\s*第\s*(\d+)\s*章", heading_text)
            if chapter_match:
                current_chapter = int(chapter_match.group(1))
                equation_counts.setdefault(current_chapter, 0)
            add_heading(doc, 2, heading_text)
            continue
        if stripped.startswith("#### "):
            flush()
            add_heading(doc, 4, stripped[5:].strip())
            continue
        if stripped.startswith("### "):
            flush()
            add_heading(doc, 3, stripped[4:].strip())
            continue
        if stripped.startswith("- "):
            flush()
            add_bullet(doc, stripped[2:].strip())
            continue
        if INLINE_MATH_RE.fullmatch(stripped):
            flush()
            if current_chapter:
                equation_counts[current_chapter] = equation_counts.get(current_chapter, 0) + 1
                eq_number = f"({current_chapter}-{equation_counts[current_chapter]})"
                add_numbered_math_paragraph(doc, stripped, eq_number)
            else:
                add_math_paragraph(doc, stripped)
            continue

        paragraph_buffer.append(stripped)

    flush()
    doc.save(str(OUTPUT))
    print(f"saved: {OUTPUT}")


if __name__ == "__main__":
    build()
