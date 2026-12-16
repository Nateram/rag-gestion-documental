"""Servidor FastAPI del sistema RAG.

Endpoints:
    GET  /                       chat web
    GET  /api/health             estado del motor
    GET  /api/models             modelos Ollama disponibles
    GET  /api/documents          lista de PDFs indexados
    GET  /api/pdf/{path:path}    sirve el PDF original (visualizar en navegador)
    POST /api/chat               consulta: model, top_k, hyde, rewrite, cache
    POST /api/summarize          resume un documento
    POST /api/cache/clear        vacia la cache de respuestas
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .rag import RAGEngine, get_engine, list_ollama_models
from .pdfgen import generate_pdf
from .organigrama import generate_organigrama_pdf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("server")


# ----------------------------------------------------------------------
# Modelos Pydantic
# ----------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    model: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_hyde: bool = False
    use_rewrite: bool = False
    use_cache: bool = True


class SourceModel(BaseModel):
    file: str
    page: int | None = None
    score: float | None = None
    snippet: str = ""
    via: str = ""


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceModel] = []
    model: str = ""
    top_k: int = 0
    techniques: list[str] = []
    rewritten_query: str = ""
    cached: bool = False


class ModelsResponse(BaseModel):
    default: str
    models: list[str]


class DocumentInfo(BaseModel):
    file: str
    chunks: int


class DocumentsResponse(BaseModel):
    total_chunks: int
    total_files: int
    categorias: dict[str, int]
    files: list[DocumentInfo]


class SummarizeRequest(BaseModel):
    file: str = Field(..., min_length=1, description="relative_path del documento")
    model: str | None = None


class SummarizeResponse(BaseModel):
    file: str
    summary: str
    chunks: int
    model: str = ""


class GeneratePDFRequest(BaseModel):
    instruction: str = Field(..., min_length=5,
                              description="Descripcion del documento a generar")
    model: str | None = None
    top_k: int = Field(default=12, ge=1, le=30)


# ----------------------------------------------------------------------
# App
# ----------------------------------------------------------------------
app = FastAPI(
    title="Sistema RAG Empresarial",
    description="API y chat web para consultar la documentacion corporativa.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if config.WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(config.WEB_DIR)), name="static")


@app.on_event("startup")
def _startup() -> None:
    print(config.describe())
    # Limpiar uploads de sesion del arranque anterior (PDFs subidos)
    try:
        # Borrar carpeta de uploads del disco
        if config.SESSION_UPLOADS_DIR.exists():
            for p in config.SESSION_UPLOADS_DIR.glob("*"):
                try:
                    p.unlink()
                except Exception:
                    pass
        config.SESSION_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.warning("No se pudo limpiar la carpeta de uploads: %s", exc)

    try:
        engine = get_engine()
        n = engine.clear_session_uploads()
        if n:
            logger.info("Limpiados %d chunks de subidas previas", n)
        logger.info("RAG inicializado correctamente.")
    except Exception as exc:
        logger.error("Error al inicializar el RAG: %s", exc)
        return

    # Aviso si hay PDFs del corpus que no estan en el indice (o al reves)
    try:
        from .ingest import index_status
        st = index_status()
        if st.get("obsolete"):
            logger.warning("INDICE OBSOLETO: se creo con otra forma de vectorizar (%r). "
                           "Reindexa con: python -m src.ingest --reset", st.get("scheme"))
        elif st["missing"] or st["extra"] or st.get("changed"):
            logger.warning(
                "INDICE DESACTUALIZADO: %d PDFs sin indexar (%s%s), %d modificados y %d "
                "ficheros indexados que ya no existen. Ejecuta: python -m src.ingest --sync",
                len(st["missing"]), ", ".join(st["missing"][:3]),
                "..." if len(st["missing"]) > 3 else "", len(st.get("changed", [])), len(st["extra"]),
            )
        else:
            logger.info("Indice al dia: %d chunks, todos los PDFs indexados.", st["chunks"])
    except Exception as exc:
        logger.warning("No se pudo comprobar el estado del indice: %s", exc)


def _safe_name(name: str) -> str:
    """Sanea un nombre de fichero para guardarlo en disco."""
    base = Path(name).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[:200]


# ----------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    index_path = config.WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="web/index.html no encontrado")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> JSONResponse:
    try:
        get_engine()
        return JSONResponse({"status": "ok", "llm": config.LLM_MODEL})
    except Exception as exc:
        return JSONResponse({"status": "error", "detail": str(exc)}, status_code=503)


@app.get("/api/models", response_model=ModelsResponse)
def models() -> ModelsResponse:
    available = list_ollama_models()
    if config.LLM_MODEL not in available:
        available = [config.LLM_MODEL] + available
    return ModelsResponse(default=config.LLM_MODEL, models=available)


@app.get("/api/documents", response_model=DocumentsResponse)
def documents() -> DocumentsResponse:
    try:
        engine: RAGEngine = get_engine()
        info = engine.list_indexed_documents()
        return DocumentsResponse(
            total_chunks=info["total_chunks"],
            total_files=info["total_files"],
            categorias=info["categorias"],
            files=[DocumentInfo(**f) for f in info["files"]],
        )
    except Exception as exc:
        logger.exception("Error listando documentos")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/pdf/{rel_path:path}")
def serve_pdf(rel_path: str) -> FileResponse:
    """Sirve un PDF de DATA_DIR o de SESSION_UPLOADS_DIR (prefijo _session/)."""
    rel_path = rel_path.replace("\\", "/").lstrip("/")

    # PDFs subidos por el usuario: viven en SESSION_UPLOADS_DIR
    if rel_path.startswith("_session/"):
        name = rel_path[len("_session/"):]
        full = (config.SESSION_UPLOADS_DIR / name).resolve()
        try:
            full.relative_to(config.SESSION_UPLOADS_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=400, detail="Ruta fuera de uploads")
    else:
        full = (config.DATA_DIR / rel_path).resolve()
        try:
            full.relative_to(config.DATA_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=400, detail="Ruta fuera de DATA_DIR")

    if not full.exists() or not full.is_file():
        raise HTTPException(status_code=404, detail=f"PDF no encontrado: {rel_path}")
    if full.suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Solo se sirven PDFs")

    return FileResponse(
        str(full),
        media_type="application/pdf",
        filename=full.name,
        headers={"Content-Disposition": f'inline; filename="{full.name}"'},
    )


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict:
    """Sube un PDF y lo indexa como parte de la SESION (se borra al reiniciar)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Falta el nombre de fichero")
    safe = _safe_name(file.filename)
    dest = config.SESSION_UPLOADS_DIR / safe
    # Guardar el binario en disco
    try:
        with dest.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo guardar: {exc}") from exc
    finally:
        await file.close()

    try:
        engine: RAGEngine = get_engine()
        info = engine.add_session_pdf(dest, safe)
        return {
            "ok": True,
            "file": info["file"],
            "rel_path": info.get("rel_path", f"_session/{safe}"),
            "pages": info["pages"],
            "chunks": info["chunks"],
            "error": info.get("error"),
        }
    except Exception as exc:
        # Si la indexacion fallo, borramos el binario para no dejar basura
        try:
            dest.unlink()
        except Exception:
            pass
        logger.exception("Error indexando PDF subido")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/session-uploads")
def list_session_uploads() -> dict:
    try:
        return {"files": get_engine().list_session_uploads()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/api/session-uploads")
def clear_session_uploads() -> dict:
    try:
        engine = get_engine()
        n = engine.clear_session_uploads()
        # Borrar tambien los binarios del disco
        for p in config.SESSION_UPLOADS_DIR.glob("*"):
            try:
                p.unlink()
            except Exception:
                pass
        return {"deleted_chunks": n}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        engine: RAGEngine = get_engine()
        response = engine.query(
            req.question,
            model=req.model,
            top_k=req.top_k,
            use_hyde=req.use_hyde,
            use_rewrite=req.use_rewrite,
            use_cache=req.use_cache,
        )
        return ChatResponse(**response.to_dict())
    except Exception as exc:
        logger.exception("Error procesando la consulta")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    try:
        engine: RAGEngine = get_engine()
        info = engine.summarize_document(req.file, model=req.model)
        return SummarizeResponse(
            file=info["file"],
            summary=info["summary"],
            chunks=info["chunks"],
            model=info.get("model", ""),
        )
    except Exception as exc:
        logger.exception("Error resumiendo documento")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/cache/clear")
def cache_clear() -> dict:
    try:
        engine: RAGEngine = get_engine()
        return engine.cache_clear()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/cache/stats")
def cache_stats() -> dict:
    try:
        return get_engine().cache_stats()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc



@app.get("/api/organigrama")
def organigrama_endpoint() -> Response:
    """Genera y devuelve un PDF con el organigrama completo de la empresa."""
    try:
        pdf_bytes, title, n = generate_organigrama_pdf()
        filename = f"{title}.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'inline; filename="{filename}"',
                "X-Generated-Title": title,
                "X-Employee-Count": str(n),
            },
        )
    except Exception as exc:
        logger.exception("Error generando organigrama")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/generate-pdf")
def generate_pdf_endpoint(req: GeneratePDFRequest) -> Response:
    """Genera un PDF a partir de una instruccion en lenguaje natural."""
    try:
        engine: RAGEngine = get_engine()
        pdf_bytes, title = generate_pdf(
            instruction=req.instruction,
            rag_engine=engine,
            model=req.model,
            top_k=req.top_k,
        )
        filename = f"{title}.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Generated-Title": title,
            },
        )
    except Exception as exc:
        logger.exception("Error generando PDF")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def main() -> None:
    uvicorn.run(
        "src.server:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
