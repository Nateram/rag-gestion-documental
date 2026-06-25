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
from datetime import date
from typing import Any

from llama_index.core import PromptTemplate
from llama_index.core.schema import QueryBundle
from llama_index.llms.ollama import Ollama
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
)

from . import config


# Prompt para que el LLM redacte un documento estructurado en Markdown
# que despues parseamos a paragraphs de reportlab.
DOC_PROMPT = PromptTemplate(
    """Eres un redactor corporativo de Papel Infinito S.A. Tu trabajo es generar el
texto de un documento PDF a partir de la peticion del usuario, apoyandote en el
CONTEXTO recuperado de la documentacion interna.

Formato esperado de la respuesta:
- Primera linea: el TITULO del documento (sin "Titulo:" ni mas).
- A continuacion, secciones separadas por dos saltos de linea.
- Cada seccion empieza con un encabezado en mayusculas en una sola linea.
- Despues del encabezado, parrafos justificados de prosa profesional.
- Usa nombres, cifras y datos del CONTEXTO cuando aporten credibilidad.
- No inventes cifras nuevas; solo usa las que aparezcan en el contexto.
- Cierra siempre con una seccion CONCLUSION y la fecha del dia.

CONTEXTO RECUPERADO:
---------------------
{context_str}
---------------------

PETICION DEL USUARIO: {query_str}

DOCUMENTO COMPLETO (titulo + secciones):"""
)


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
        name="DocFooter",
        parent=styles["BodyText"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        textColor=HexColor("#5b6b7c"),
        alignment=TA_CENTER,
        spaceBefore=30,
    ))
    return styles


def _text_to_flowables(text: str, styles) -> list:
    """Convierte el texto generado por el LLM en flowables de reportlab.

    Estrategia de parsing simple:
    * La primera linea no vacia es el TITULO.
    * Lineas en MAYUSCULAS (>3 letras) se tratan como encabezado de seccion.
    * Las demas lineas se agrupan en parrafos separados por linea vacia.
    """
    parts = [p.strip() for p in text.strip().split("\n") if p.strip()]
    if not parts:
        return [Paragraph("Documento vacio", styles["DocBody"])]

    flow = [Paragraph(parts[0], styles["DocTitle"]), Spacer(1, 8)]
    buf: list[str] = []

    def flush_paragraph():
        if buf:
            flow.append(Paragraph(" ".join(buf), styles["DocBody"]))
            buf.clear()

    for line in parts[1:]:
        # heuristica de seccion: linea corta, casi toda en mayusculas
        if (len(line) < 60 and
                sum(1 for c in line if c.isupper()) >= max(3, len(line) * 0.6)):
            flush_paragraph()
            flow.append(Paragraph(line, styles["DocH1"]))
        else:
            buf.append(line)
    flush_paragraph()

    flow.append(Paragraph(
        f"Documento generado por el Asistente Corporativo el {date.today().isoformat()}.",
        styles["DocFooter"],
    ))
    return flow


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
    prompt = DOC_PROMPT.format(context_str=context_str, query_str=instruction)
    raw_text = str(llm.complete(prompt)).strip()

    # 3) Extraer titulo (primera linea) para el nombre del fichero
    title_line = raw_text.split("\n", 1)[0].strip() if raw_text else "Documento"
    safe_title = "".join(c if c.isalnum() or c in "._- " else "_" for c in title_line)[:80]
    if not safe_title:
        safe_title = "Documento"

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
