"""Generacion automatica del organigrama de Papel Infinito S.A.

Reune todos los empleados a partir de:
    - los CVs (carpeta CVs_Empleados/)
    - los contratos (carpeta Contratos/)
extrayendo nombre + cargo desde el propio nombre de fichero
(p. ej. "Contrato_Pam_Beesly_Vendedora.pdf" -> nombre "Pam Beesly", cargo "Vendedora").

Despues genera un PDF estructurado por departamentos, con el CEO en cabeza
y el resto agrupado segun el cargo. Esto evita depender de que el LLM
recuerde a todos los empleados, problema clasico del RAG cuando el corpus
contiene mas entidades de las que caben en una sola ventana de contexto.
"""
from __future__ import annotations

import io
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether,
)

from . import config


# Asignacion (heuristica) de cargos a departamentos. Se usa solo para
# ordenar la salida; cargos no clasificados van a "Otros".
DEPARTAMENTOS = {
    "Direccion": ["ceo", "director", "directora"],
    "Recursos Humanos": ["rrhh", "recursos humanos", "rh", "people"],
    "Finanzas": ["finanzas", "contable", "contadora", "contador", "nomina", "auditor"],
    "Ventas": ["ventas", "vendedor", "vendedora", "comercial"],
    "Tecnologia / Datos": ["analista", "datos", "data", "ti", "sistemas", "tecnologia"],
    "Recepcion / Soporte": ["recepcion", "soporte", "asistente"],
}


@dataclass
class Empleado:
    nombre: str
    cargo: str = ""
    fuente_cv: str = ""
    fuente_contrato: str = ""

    @property
    def departamento(self) -> str:
        c = self.cargo.lower()
        for dpto, keywords in DEPARTAMENTOS.items():
            if any(k in c for k in keywords):
                return dpto
        return "Otros"


def _norm_name(parts: list[str]) -> str:
    """Junta y normaliza partes del nombre extraidas del filename."""
    return " ".join(w.capitalize() for w in parts if w).strip()


_PREFIX_CV = re.compile(r"^cv[_-]", re.IGNORECASE)
_PREFIX_CONTRATO = re.compile(r"^contrato[_-]", re.IGNORECASE)


def _parse_cv_filename(fname: str) -> tuple[str, str] | None:
    """CV_Pam_Beesly.pdf -> ('Pam Beesly', '')."""
    stem = Path(fname).stem
    if not _PREFIX_CV.match(stem):
        return None
    rest = _PREFIX_CV.sub("", stem)
    parts = rest.split("_")
    return _norm_name(parts), ""


def _parse_contrato_filename(fname: str) -> tuple[str, str] | None:
    """Contrato_Pam_Beesly_Vendedora.pdf -> ('Pam Beesly', 'Vendedora')."""
    stem = Path(fname).stem
    if not _PREFIX_CONTRATO.match(stem):
        return None
    rest = _PREFIX_CONTRATO.sub("", stem)
    parts = rest.split("_")
    if len(parts) < 2:
        return _norm_name(parts), ""
    # Heuristica: nombre = primeras 2 palabras, cargo = resto
    # (los nombres compuestos de 3 palabras son raros en este corpus)
    nombre = _norm_name(parts[:2])
    cargo = " ".join(parts[2:]).replace("_", " ")
    return nombre, cargo


def gather_empleados(data_dir: Path | None = None) -> list[Empleado]:
    """Recorre los PDFs de CVs y contratos y devuelve la lista de empleados.

    Esta funcion se utiliza UNICAMENTE para construir el organigrama explicito
    (endpoint /api/organigrama, boton "Organigrama" de la UI), no para inyectar
    datos en las respuestas del RAG. Solo extrae nombre y cargo del nombre de
    fichero; el resto de informacion (correo, telefono, experiencia) debe
    obtenerse mediante el motor RAG sobre los chunks indexados.
    """
    data_dir = data_dir or config.DATA_DIR
    empleados: dict[str, Empleado] = {}

    contratos_dir = data_dir / "Contratos"
    if contratos_dir.is_dir():
        for pdf in sorted(contratos_dir.glob("*.pdf")):
            parsed = _parse_contrato_filename(pdf.name)
            if not parsed:
                continue
            nombre, cargo = parsed
            emp = empleados.setdefault(nombre, Empleado(nombre=nombre))
            if cargo:
                emp.cargo = cargo
            emp.fuente_contrato = f"Contratos/{pdf.name}"

    cvs_dir = data_dir / "CVs_Empleados"
    if cvs_dir.is_dir():
        for pdf in sorted(cvs_dir.glob("*.pdf")):
            parsed = _parse_cv_filename(pdf.name)
            if not parsed:
                continue
            nombre, _ = parsed
            emp = empleados.setdefault(nombre, Empleado(nombre=nombre))
            emp.fuente_cv = f"CVs_Empleados/{pdf.name}"

    return sorted(empleados.values(), key=lambda e: e.nombre)


def _styles():
    s = getSampleStyleSheet()
    azul = HexColor("#0096cc")
    s.add(ParagraphStyle(
        name="OrgTitle", parent=s["Title"],
        fontName="Helvetica-Bold", fontSize=20, leading=24,
        textColor=azul, alignment=TA_CENTER, spaceAfter=12,
    ))
    s.add(ParagraphStyle(
        name="OrgSubtitle", parent=s["BodyText"],
        fontName="Helvetica-Oblique", fontSize=11, leading=14,
        textColor=HexColor("#5b6b7c"), alignment=TA_CENTER, spaceAfter=18,
    ))
    s.add(ParagraphStyle(
        name="OrgDpto", parent=s["Heading2"],
        fontName="Helvetica-Bold", fontSize=14, leading=18,
        textColor=azul, spaceBefore=14, spaceAfter=6,
    ))
    s.add(ParagraphStyle(
        name="OrgBody", parent=s["BodyText"],
        fontName="Helvetica", fontSize=10, leading=13, alignment=TA_LEFT,
    ))
    s.add(ParagraphStyle(
        name="OrgFooter", parent=s["BodyText"],
        fontName="Helvetica-Oblique", fontSize=9,
        textColor=HexColor("#5b6b7c"),
        alignment=TA_CENTER, spaceBefore=20,
    ))
    return s


def _empleado_table_row(emp: Empleado, styles) -> list:
    nombre = Paragraph(f"<b>{emp.nombre}</b>", styles["OrgBody"])
    cargo = Paragraph(emp.cargo or "(sin contrato)", styles["OrgBody"])
    fuentes = []
    if emp.fuente_cv:
        fuentes.append(emp.fuente_cv.split("/")[-1])
    if emp.fuente_contrato:
        fuentes.append(emp.fuente_contrato.split("/")[-1])
    fuentes_p = Paragraph("<font size=8 color='#5b6b7c'>" +
                          " &middot; ".join(fuentes) + "</font>",
                          styles["OrgBody"])
    return [nombre, cargo, fuentes_p]


def generate_organigrama_pdf(data_dir: Path | None = None) -> tuple[bytes, str, int]:
    """Genera el organigrama y devuelve (bytes_pdf, titulo, n_empleados)."""
    empleados = gather_empleados(data_dir)
    titulo = "Organigrama_Papel_Infinito"

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2.0 * cm, rightMargin=2.0 * cm,
        topMargin=2.0 * cm, bottomMargin=2.0 * cm,
        title="Organigrama - Papel Infinito S.A.",
        author="Asistente Corporativo - Papel Infinito S.A.",
    )
    styles = _styles()

    flow = [
        Paragraph("Organigrama - Papel Infinito S.A.", styles["OrgTitle"]),
        Paragraph(
            f"Listado completo de empleados extraido de la documentacion interna "
            f"({len(empleados)} personas en plantilla).",
            styles["OrgSubtitle"],
        ),
    ]

    # Agrupar por departamento. Direccion siempre primero.
    por_dpto: dict[str, list[Empleado]] = defaultdict(list)
    for emp in empleados:
        por_dpto[emp.departamento].append(emp)

    orden_dptos = ["Direccion", "Recursos Humanos", "Finanzas",
                   "Ventas", "Tecnologia / Datos",
                   "Recepcion / Soporte", "Otros"]

    for dpto in orden_dptos:
        if dpto not in por_dpto:
            continue
        miembros = por_dpto[dpto]
        bloque = [Paragraph(f"{dpto} ({len(miembros)})", styles["OrgDpto"])]

        # Tabla limpia: Nombre / Cargo / Fuentes documentales
        data = [[
            Paragraph("<b>Nombre</b>", styles["OrgBody"]),
            Paragraph("<b>Cargo</b>", styles["OrgBody"]),
            Paragraph("<b>Fuentes documentales</b>", styles["OrgBody"]),
        ]]
        for emp in miembros:
            data.append(_empleado_table_row(emp, styles))
        tabla = Table(data, colWidths=[4.5 * cm, 5.0 * cm, 7.5 * cm], hAlign="LEFT")
        tabla.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HexColor("#eaf6fb")),
            ("BOX", (0, 0), (-1, -1), 0.5, HexColor("#c5d3e0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, HexColor("#e1e5eb")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        bloque.append(tabla)
        bloque.append(Spacer(1, 6))
        flow.append(KeepTogether(bloque))

    flow.append(Paragraph(
        f"Organigrama generado por el Asistente Corporativo el "
        f"{date.today().isoformat()}.",
        styles["OrgFooter"],
    ))

    doc.build(flow)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes, titulo, len(empleados)
