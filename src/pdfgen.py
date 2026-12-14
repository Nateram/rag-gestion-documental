"""Generación de documentos PDF a partir de instrucciones del usuario.

El flujo: el usuario describe lo que quiere ("Genera una propuesta de aumento
salarial para Pam Beesly basada en su rendimiento"), el sistema:
  1. Recupera contexto relevante de la base vectorial (RAG estandar).
  2. Pide al LLM que redacte el documento usando ese contexto.
  3. Convierte el texto a un PDF estructurado con reportlab.
  4. Devuelve los bytes del PDF para descarga directa.
"""
from __future__ import annotations

import io
import re
import unicodedata
from datetime import date
from xml.sax.saxutils import escape
from typing import Any

from llama_index.core import PromptTemplate
from llama_index.core.schema import QueryBundle
from llama_index.llms.ollama import Ollama
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem,
)

from . import config


# Prompt para que el LLM redacte un documento estructurado en Markdown
# que despues parseamos a paragraphs de reportlab.
DOC_PROMPT = PromptTemplate(
    """Eres un redactor corporativo de Papel Infinito S.A. Tu trabajo es generar el
texto de un documento PDF a partir de la peticion del usuario, apoyandote en el
CONTEXTO recuperado de la documentacion interna.

Formato esperado de la respuesta (TEXTO PLANO, sin Markdown):
- Primera linea: el TITULO del documento (sin "Titulo:" ni mas). No lo repitas despues.
- A continuacion, secciones separadas por una linea en blanco.
- Cada seccion empieza con un encabezado en MAYUSCULAS en una sola linea.
- Despues del encabezado, parrafos de prosa profesional; cada parrafo en su propia linea.
- Si necesitas una lista, pon cada elemento en su propia linea empezando por "- ".
- NO uses asteriscos (** o *), almohadillas (#) ni ningun otro simbolo de Markdown.
- Usa nombres, cifras y datos del CONTEXTO cuando aporten credibilidad.
- No inventes cifras nuevas; usa solo las del contexto o las que pida el usuario.
- No dejes huecos para rellenar entre corchetes ([ciudad], [fecha], [nombre]...).
- Cierra siempre con una seccion CONCLUSION. La fecha del documento es {fecha_hoy}.

CONTEXTO RECUPERADO:
---------------------
{context_str}
---------------------

PETICION DEL USUARIO: {query_str}

DOCUMENTO COMPLETO (titulo + secciones):"""
)

_MESES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
          "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def _fecha_es(d: date) -> str:
    return f"{d.day} de {_MESES[d.month - 1]} de {d.year}"


def _build_styles():
    """Hojas de estilo del PDF (tipos: title, h1, body, footer)."""
    styles = getSampleStyleSheet()
    azulunir = HexColor("#0096cc")
    styles.add(ParagraphStyle(
        name="DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=azulunir,
        alignment=TA_CENTER,
        spaceAfter=18,
    ))
    styles.add(ParagraphStyle(
        name="DocH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=azulunir,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=1,          # nunca un encabezado solo al final de pagina
    ))
    styles.add(ParagraphStyle(
        name="DocBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="DocLeft",
        parent=styles["DocBody"],
        alignment=TA_LEFT,
    ))
    styles.add(ParagraphStyle(
        name="DocBullet",
        parent=styles["DocBody"],
        alignment=TA_LEFT,
        spaceAfter=3,
    ))
    styles.add(ParagraphStyle(
        name="DocFooter",
        parent=styles["BodyText"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        textColor=HexColor("#5b6b7c"),
        alignment=TA_CENTER,
        spaceBefore=30,
    ))
    return styles


# --- Limpieza del texto del LLM ------------------------------------------
# Aunque el prompt pide texto plano, los modelos pequenos suelen devolver
# Markdown (**negrita**, "* " para listas, "# " para titulos). Lo traducimos
# a la estructura del PDF en vez de dejar los simbolos impresos.
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022+]|\d+[.)])\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+")
_PREAMBLE_RE = re.compile(
    r"^(aqui (tienes|esta)|a continuacion|claro|por supuesto|este es el documento)",
    re.IGNORECASE,
)


def _strip_md(line: str) -> str:
    """Quita la sintaxis Markdown que envuelve una linea completa."""
    line = line.strip()
    line = re.sub(r"^#{1,6}\s*", "", line)               # # Titulo
    line = re.sub(r"^(titulo|title)\s*:\s*", "", line, flags=re.IGNORECASE)
    # **Linea entera** / __Linea entera__ / *Linea*
    m = re.fullmatch(r"(\*\*|__|\*)((?:(?!\1).)+)\1:?", line)
    if m:
        line = m.group(2).strip()
    return line.strip()


def _inline_markup(text: str) -> str:
    """Escapa el texto para reportlab y convierte **x** en negrita."""
    # Huecos que el modelo deja para rellenar ("[ciudad]") -> linea en blanco
    text = re.sub(r"\[[^\]\n]{1,40}\]", "__________", text)
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])__(?!_)(.+?)(?<!_)__(?![\w*])", r"<b>\1</b>", text)
    # Asteriscos sueltos que hayan quedado (p. ej. "*" de cursiva)
    text = re.sub(r"(?<!\w)\*(\S.*?\S|\S)\*(?!\w)", r"<i>\1</i>", text)
    return text.replace("*", "")


def _plain(text: str) -> str:
    return re.sub(r"[*_#`]", "", text).strip()


def _is_heading(line: str) -> bool:
    """Linea corta cuyas letras estan casi todas en mayusculas."""
    if len(line) > 80 or line.endswith((".", ",", ";")) and len(line) > 40:
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 3:
        return False
    return sum(1 for c in letters if c.isupper()) >= len(letters) * 0.8


# Palabras con las que no termina una frase: si una linea acaba en una de
# ellas, la siguiente es su continuacion (el modelo copia los saltos de linea
# del PDF original en mitad de las frases).
_CONNECTIVES = {
    "a", "al", "con", "de", "del", "el", "en", "la", "las", "lo", "los", "o",
    "para", "por", "que", "se", "su", "sus", "un", "una", "y", "e", "u", "le",
    "les", "como", "entre", "sin", "sobre", "segun",
}


def _continues(prev: str, line: str) -> bool:
    """True si `line` es la continuacion de la frase cortada en `prev`."""
    prev = _plain(prev)
    if not prev or prev[-1] in ".:;!?" or "___" in prev:
        return False
    if line[:1].islower():
        return True
    if prev.endswith((",", "-")):
        return True
    last = re.split(r"\s+", prev)[-1].lower()
    return last in _CONNECTIVES


def _norm_heading(line: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _plain(line).lower())


def clean_title(raw_text: str) -> str:
    """Titulo del documento: primera linea util, sin Markdown."""
    for line in raw_text.splitlines():
        t = _plain(_strip_md(line))
        if t and not _PREAMBLE_RE.match(t):
            return t
    return "Documento"


def _text_to_flowables(text: str, styles) -> list:
    """Convierte el texto generado por el LLM en flowables de reportlab.

    * La primera linea util es el TITULO (las frases de cortesia del
      modelo, tipo "Aqui tienes el documento:", se descartan).
    * Lineas cortas en MAYUSCULAS (o envueltas en **...**) son encabezados.
      Un encabezado igual al titulo o a otro ya puesto se omite.
    * Lineas que empiezan por "- ", "* " o "1. " (si no son encabezado)
      se agrupan en listas con vinetas.
    * El resto son parrafos: una linea por parrafo, salvo que la linea
      anterior quede cortada a mitad de frase (entonces se unen).
    """
    lines = [ln.rstrip() for ln in text.strip().splitlines()]
    while lines and (not lines[0].strip()
                     or _PREAMBLE_RE.match(_plain(lines[0]))):
        lines.pop(0)
    if not lines:
        return [Paragraph("Documento vacio", styles["DocBody"])]

    title = _plain(_strip_md(lines[0]))
    flow = [Paragraph(escape(title), styles["DocTitle"]), Spacer(1, 8)]
    seen_headings = {_norm_heading(title)}
    bullets: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph():
        if paragraph:
            text = " ".join(paragraph)
            text = re.sub(r"(\w)- (\w)", r"\1\2", text)   # COMER- CIAL -> COMERCIAL
            # Lineas cortas y de firma ("Firma: ______") sin justificar
            short = len(paragraph) == 1 and (len(text) < 70 or "___" in text)
            style = styles["DocLeft"] if short else styles["DocBody"]
            flow.append(Paragraph(_inline_markup(text), style))
            paragraph.clear()

    def flush_bullets():
        if bullets:
            flow.append(ListFlowable(
                [ListItem(Paragraph(b, styles["DocBullet"]), leftIndent=14)
                 for b in bullets],
                bulletType="bullet", start="\u2022", leftIndent=14,
                bulletFontSize=9,
            ))
            flow.append(Spacer(1, 4))
            bullets.clear()

    for raw in lines[1:]:
        if not raw.strip():
            flush_paragraph()
            flush_bullets()
            continue
        line = _strip_md(raw)
        if not line:
            continue
        # Encabezado: "**3. REMUNERACION**", "## Conclusion", "CONCLUSION"
        whole_bold = bool(re.fullmatch(r"\s*(\*\*|__)(?:(?!\1).)+\1:?\s*", raw)) and len(line) < 80
        md_marked = whole_bold or raw.lstrip().startswith(("#", "* ", "- ", "\u2022"))
        # Frase cortada ("...el cargo de" + "JEFE DE VENTAS, con..."): se une
        # aunque la continuacion vaya en mayusculas.
        if paragraph and not bullets and not md_marked and _continues(paragraph[-1], line):
            paragraph.append(line)
            continue
        is_heading = "___" not in line and (
            raw.lstrip().startswith("#") or whole_bold or _is_heading(_plain(line)))
        if is_heading:
            flush_paragraph()
            flush_bullets()
            key = _norm_heading(line)
            if key and key not in seen_headings:
                seen_headings.add(key)
                flow.append(Paragraph(_inline_markup(line), styles["DocH1"]))
            continue
        m = _BULLET_RE.match(line)
        if m and not _NUMBERED_RE.match(line):
            flush_paragraph()
            bullets.append(_inline_markup(m.group(1)))
            continue
        if bullets and line[:1].islower():
            bullets[-1] += " " + _inline_markup(line)   # vineta partida en 2 lineas
            continue
        flush_bullets()
        if paragraph and _continues(paragraph[-1], line):
            paragraph.append(line)
            continue
        flush_paragraph()
        paragraph.append(line)
    flush_paragraph()
    flush_bullets()

    flow.append(Paragraph(
        f"Documento generado por el Asistente Corporativo el {date.today().isoformat()}.",
        styles["DocFooter"],
    ))
    return flow


def safe_filename(title: str) -> str:
    """Nombre de fichero ASCII (las cabeceras HTTP no admiten otra cosa)."""
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    safe = re.sub(r"[^A-Za-z0-9._ -]+", "", ascii_title)
    safe = re.sub(r"\s+", " ", safe).strip(" ._-")[:80]
    return safe or "Documento"


def generate_pdf(
    instruction: str,
    rag_engine,
    model: str | None = None,
    top_k: int = 12,
) -> tuple[bytes, str]:
    """Genera un PDF a partir de una instruccion del usuario.

    Devuelve (bytes_pdf, titulo_documento).
    """
    chosen_model = (model or config.LLM_MODEL).strip()

    # 1) Recuperar contexto con el motor RAG (sin generar respuesta aun)
    retriever = rag_engine._index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(instruction)
    ctx_blocks = []
    for sn in nodes:
        meta = sn.node.metadata or {}
        tag = meta.get("relative_path") or meta.get("file_name", "doc")
        ctx_blocks.append(f"[{tag}]\n{sn.node.get_content().strip()}")
    context_str = "\n\n".join(ctx_blocks)

    # 2) Pedir al LLM que redacte el documento
    llm: Ollama = rag_engine._get_llm(chosen_model)
    prompt = DOC_PROMPT.format(context_str=context_str, query_str=instruction,
                               fecha_hoy=_fecha_es(date.today()))
    raw_text = str(llm.complete(prompt)).strip()

    # 3) Titulo limpio (sin Markdown) para la portada y el nombre del fichero
    title_line = clean_title(raw_text) if raw_text else "Documento"
    safe_title = safe_filename(title_line)

    # 4) Construir el PDF en memoria
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2.5 * cm,
        rightMargin=2.5 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.0 * cm,
        title=title_line,
        author="Asistente Corporativo - Papel Infinito S.A.",
    )
    styles = _build_styles()
    flow = _text_to_flowables(raw_text, styles)
    doc.build(flow)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes, safe_title
