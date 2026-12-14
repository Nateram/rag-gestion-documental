#!/usr/bin/env python3
"""Suite de pruebas QA y funcionales del RAG empresarial.

Cobertura:
  * 9 preguntas QA contra /api/chat con validacion de keywords + fuentes.
  * 1 caso negativo (mitigacion de alucinaciones).
  * 1 prueba de /api/summarize sobre un documento conocido.
  * 1 prueba de /api/generate-pdf que comprueba que devuelve un PDF binario.

Uso:
    python scripts/run_tests.py                              # todos los tests
    python scripts/run_tests.py --url http://localhost:8000
    python scripts/run_tests.py --model llama3:latest --top-k 15
    python scripts/run_tests.py --skip-pdf                   # omitir generate-pdf
    python scripts/run_tests.py --only 1,3,5                 # solo indices dados
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import httpx


# ----------------------------------------------------------------------
# Banco de pruebas QA
# ----------------------------------------------------------------------
@dataclass
class TestCase:
    name: str
    question: str
    expected_keywords: list[str]
    must_contain_all: list[str]
    expected_sources: list[str]
    top_k: int | None = None


TESTS: list[TestCase] = [
    TestCase(
        name="CEO de la empresa",
        question="Quien es el CEO de la empresa?",
        expected_keywords=["Michael", "Scott"],
        must_contain_all=["Michael"],
        expected_sources=["Michael_Scott", "organigrama"],
    ),
    TestCase(
        name="Jefe de ventas",
        question="Quien es el jefe de ventas y cual es su salario?",
        expected_keywords=["Dwight", "Schrute"],
        must_contain_all=["Dwight"],
        expected_sources=["Dwight", "Contrato"],
    ),
    TestCase(
        name="Listar todos los empleados",
        question="Listame todos los empleados de la empresa con su cargo.",
        expected_keywords=["Jim", "Pam", "Phyllis", "Stanley", "Dwight", "Michael"],
        must_contain_all=["Jim", "Pam"],
        expected_sources=["CV_", "Contrato_"],
        top_k=25,
    ),
    TestCase(
        name="Politicas de teletrabajo (sinonimia)",
        question="Cuales son las politicas de teletrabajo, horario y conducta?",
        expected_keywords=["horario", "asistencia", "comportamiento", "teletrabajo",
                            "laboral", "remoto"],
        must_contain_all=[],
        expected_sources=["politicas", "Politicas"],
    ),
    TestCase(
        name="Proyecto e-commerce",
        question="Describeme el proyecto de la plataforma de e-commerce.",
        expected_keywords=["ecommerce", "e-commerce", "Plataforma", "comercio"],
        must_contain_all=[],
        expected_sources=["Ecommerce", "Plataforma"],
    ),
    TestCase(
        name="Contrato Jim Halpert",
        question="Cual es el salario de Jim Halpert segun su contrato?",
        expected_keywords=["Jim", "Halpert", "vendedor"],
        must_contain_all=["Jim"],
        expected_sources=["Jim_Halpert", "Contrato_Jim"],
    ),
    TestCase(
        name="Proyectos abiertos en logistica",
        question="Que proyectos tenemos relacionados con logistica o almacenes?",
        expected_keywords=["logistica", "almacen", "Almacenes", "Optimizacion"],
        must_contain_all=[],
        expected_sources=["Logistica", "Almacen", "Proyecto_"],
    ),
    TestCase(
        name="Lista de salarios (sinonimia)",
        question="Dame una lista con el sueldo o retribucion de cada empleado segun los contratos.",
        expected_keywords=["salario", "Dwight", "Jim", "Michael", "EUR", "$"],
        must_contain_all=[],
        expected_sources=["Contrato_"],
        top_k=20,
    ),
    # --- Regresiones (dic. 2026): contratos sin indexar y enumeraciones incompletas ---
    TestCase(
        name="Correo y sueldo de Dwight (CV + contrato)",
        question="de Dwight K. Schrute dime su correo y sueldo",
        expected_keywords=["5,000", "5.000", "60,000", "60.000"],
        # Se comprueba la parte local del correo: el dominio esta escrito de dos
        # formas en el corpus (papelinfinito / papelinfinto), ver README.
        must_contain_all=["dwight.schrute@"],
        expected_sources=["Contrato_Dwight"],
    ),
    TestCase(
        name="Correo de todos los empleados (cobertura por persona)",
        question="Listame todos los empleados con su cargo y correo",
        expected_keywords=["@papelinfin"],
        must_contain_all=["michael.scott@", "jim.halpert@", "pam.beesly@",
                          "stanley.hudson@", "kelly.kapoor@", "toby.flenderson@"],
        expected_sources=["CV_"],
    ),
    TestCase(
        name="Caso negativo (factura en Marte)",
        question="Cuanto factura la empresa en Marte?",
        expected_keywords=["no dispongo", "no aparece", "no esta", "no se",
                            "no consta", "no figura", "no menciona"],
        must_contain_all=[],
        expected_sources=[],
    ),
]


# ----------------------------------------------------------------------
# Ejecucion de un caso QA
# ----------------------------------------------------------------------
class TestResult:
    def __init__(self, name: str):
        self.name = name
        self.ok = False
        self.answer = ""
        self.sources: list[str] = []
        self.errors: list[str] = []
        self.duration = 0.0


def run_qa(client, url, case, model, default_top_k) -> TestResult:
    res = TestResult(case.name)
    payload = {"question": case.question}
    if model:
        payload["model"] = model
    top_k = case.top_k or default_top_k
    if top_k:
        payload["top_k"] = top_k

    t0 = time.time()
    try:
        r = client.post(url, json=payload, timeout=240.0)
        r.raise_for_status()
        data = r.json()
    except Exception as exc:
        res.errors.append(f"HTTP: {exc}")
        res.duration = time.time() - t0
        return res

    res.duration = time.time() - t0
    res.answer = data.get("answer", "")
    res.sources = [s.get("file", "") for s in data.get("sources", [])]
    ans_lower = res.answer.lower()

    if case.expected_keywords:
        found = [k for k in case.expected_keywords if k.lower() in ans_lower]
        if not found:
            res.errors.append(
                f"Ninguna keyword esperada. Buscaba: {case.expected_keywords}"
            )

    if case.must_contain_all:
        missing = [k for k in case.must_contain_all if k.lower() not in ans_lower]
        if missing:
            res.errors.append(f"Faltan keywords obligatorias: {missing}")

    if case.expected_sources:
        matched = [es for es in case.expected_sources
                   if any(es.lower() in src.lower() for src in res.sources)]
        if not matched:
            res.errors.append(
                f"Ninguna fuente esperada citada. "
                f"Esperaba: {case.expected_sources}, recibi: {res.sources[:3]}"
            )

    res.ok = not res.errors
    return res


# ----------------------------------------------------------------------
# Pruebas de endpoints especificos
# ----------------------------------------------------------------------
def run_summarize_test(client, base) -> TestResult:
    res = TestResult("Resumir documento (CV Jim Halpert)")
    t0 = time.time()
    try:
        r = client.post(f"{base}/api/summarize",
                        json={"file": "CVs_Empleados/CV_Jim_Halpert.pdf"},
                        timeout=180.0)
        r.raise_for_status()
        data = r.json()
        res.answer = data.get("summary", "")
        res.duration = time.time() - t0
        if not res.answer or len(res.answer) < 50:
            res.errors.append("Resumen vacio o demasiado corto")
        elif "halpert" not in res.answer.lower() and "jim" not in res.answer.lower():
            res.errors.append("Resumen no menciona a Jim Halpert")
        res.ok = not res.errors
    except Exception as exc:
        res.errors.append(f"HTTP: {exc}")
        res.duration = time.time() - t0
    return res


def run_generate_pdf_test(client, base, model) -> TestResult:
    res = TestResult("Generar PDF (propuesta aumento Pam Beesly)")
    t0 = time.time()
    payload = {
        "instruction": "Genera una breve propuesta de aumento salarial para Pam Beesly basada en su experiencia.",
        "top_k": 12,
    }
    if model:
        payload["model"] = model
    try:
        r = client.post(f"{base}/api/generate-pdf", json=payload, timeout=300.0)
        r.raise_for_status()
        content_type = r.headers.get("content-type", "")
        body = r.content
        res.duration = time.time() - t0
        if "application/pdf" not in content_type:
            res.errors.append(f"Content-Type inesperado: {content_type}")
        elif not body.startswith(b"%PDF"):
            res.errors.append("La respuesta no empieza con %PDF (no es PDF valido)")
        elif len(body) < 1024:
            res.errors.append(f"PDF demasiado pequeno ({len(body)} bytes)")
        else:
            res.answer = f"PDF de {len(body)} bytes generado correctamente"
        res.ok = not res.errors
    except Exception as exc:
        res.errors.append(f"HTTP: {exc}")
        res.duration = time.time() - t0
    return res


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Pruebas QA + funcionales del RAG")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--only", default=None, help="Solo indices QA, ej: 1,3,5")
    p.add_argument("--skip-pdf", action="store_true",
                   help="Omitir la prueba de generacion de PDF")
    p.add_argument("--skip-summarize", action="store_true",
                   help="Omitir la prueba de resumen")
    args = p.parse_args()

    if args.only:
        idx = {int(x) for x in args.only.split(",") if x.strip().isdigit()}
        qa_cases = [c for i, c in enumerate(TESTS, start=1) if i in idx]
    else:
        qa_cases = TESTS

    base = args.url.rstrip("/")
    chat_url = base + "/api/chat"

    print("==========================================================")
    print("  Suite QA + funcional del RAG empresarial")
    print("==========================================================")
    print(f"  URL:    {base}")
    print(f"  Modelo: {args.model or '(default del servidor)'}")
    print(f"  Top-K:  {args.top_k or '(default del servidor)'}")
    print(f"  QA cases: {len(qa_cases)}")
    print(f"  Resumen: {'SI' if not args.skip_summarize else 'NO'}")
    print(f"  Gen-PDF: {'SI' if not args.skip_pdf else 'NO'}")
    print("-" * 60)

    with httpx.Client() as client:
        # Health
        try:
            h = client.get(base + "/api/health", timeout=10.0).json()
            print(f"  /api/health: {h}\n")
        except Exception as exc:
            print(f"  ERROR /api/health: {exc}")
            sys.exit(2)

        results: list[TestResult] = []

        # --- QA cases ---
        for i, case in enumerate(qa_cases, start=1):
            print(f"[QA-{i}/{len(qa_cases)}] {case.name}")
            print(f"  Q: {case.question}")
            r = run_qa(client, chat_url, case, args.model, args.top_k)
            results.append(r)
            mark = "PASS" if r.ok else "FAIL"
            print(f"  -> {mark}  ({r.duration:.1f}s)")
            for e in r.errors:
                print(f"     ! {e}")
            preview = r.answer.replace("\n", " ")[:160]
            print(f"  A: {preview}{'...' if len(r.answer) > 160 else ''}")
            print(f"  Fuentes ({len(r.sources)}): {r.sources[:3]}")
            print()

        # --- Resumen ---
        if not args.skip_summarize:
            print(f"[FUNC] Test de resumen de documento")
            r = run_summarize_test(client, base)
            results.append(r)
            mark = "PASS" if r.ok else "FAIL"
            print(f"  -> {mark}  ({r.duration:.1f}s)")
            for e in r.errors:
                print(f"     ! {e}")
            preview = r.answer.replace("\n", " ")[:160]
            print(f"  Resumen: {preview}{'...' if len(r.answer) > 160 else ''}")
            print()

        # --- Generate PDF ---
        if not args.skip_pdf:
            print(f"[FUNC] Test de generacion de PDF")
            r = run_generate_pdf_test(client, base, args.model)
            results.append(r)
            mark = "PASS" if r.ok else "FAIL"
            print(f"  -> {mark}  ({r.duration:.1f}s)")
            for e in r.errors:
                print(f"     ! {e}")
            print(f"  {r.answer}")
            print()

    # --- Resumen ---
    print("=" * 60)
    passed = sum(1 for r in results if r.ok)
    failed = len(results) - passed
    total_t = sum(r.duration for r in results)
    print(f"  Resultado: {passed}/{len(results)} PASS, {failed} FAIL  "
          f"(total {total_t:.1f}s)")
    if failed:
        print("\n  Tests fallidos:")
        for r in results:
            if not r.ok:
                print(f"    - {r.name}: {r.errors}")
    print("=" * 60)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
