"""Configuración centralizada del sistema RAG.

Todos los valores se pueden sobreescribir mediante variables de entorno
(o un fichero ``.env`` en la raíz del proyecto).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Rutas ---
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = Path(os.getenv("DATA_DIR", ROOT_DIR / "data" / "pdfs")).resolve()
STORAGE_DIR: Path = Path(os.getenv("STORAGE_DIR", ROOT_DIR / "storage")).resolve()
# Carpeta temporal donde se guardan los PDFs subidos por el usuario en
# tiempo de ejecucion. Se vacia al arrancar el servidor.
SESSION_UPLOADS_DIR: Path = Path(os.getenv(
    "SESSION_UPLOADS_DIR", ROOT_DIR / "storage" / "session_uploads")).resolve()
WEB_DIR: Path = ROOT_DIR / "web"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
SESSION_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# --- ChromaDB ---
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "documentacion_empresa")
# True para usar servidor HTTP (docker compose), False para PersistentClient local
CHROMA_HTTP: bool = os.getenv("CHROMA_HTTP", "false").lower() in {"1", "true", "yes"}
CHROMA_HTTP_HOST: str = os.getenv("CHROMA_HTTP_HOST", "localhost")
CHROMA_HTTP_PORT: int = int(os.getenv("CHROMA_HTTP_PORT", "8001"))

# --- LLM (Ollama) ---
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama3:latest")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_REQUEST_TIMEOUT: float = float(os.getenv("LLM_REQUEST_TIMEOUT", "180.0"))
# Ventana de contexto: limita el num_ctx que Ollama reserva. Demasiado alto
# -> mucha RAM/VRAM (KV cache); demasiado bajo -> Ollama TRUNCA el prompt
# silenciosamente y el LLM no ve los primeros chunks (los mas relevantes).
# Calculo: top_k=30 * chunk_size=512 = 15360 tokens + prompt + plantilla
# completa + bloques forzados por boost = hasta ~17000 tokens. Usamos 16384
# (16K) que cabe holgadamente en una GPU de 16 GB con un 8B Q8 y los modelos
# llama3 / llama3.1 / mistral lo soportan sin recompilar.
LLM_CONTEXT_WINDOW: int = int(os.getenv("LLM_CONTEXT_WINDOW", "16384"))
# Tope de tokens a generar en la respuesta (evita respuestas infinitas y ahorra RAM).
# 2048 da margen para enumerar 14+ empleados con todos sus campos sin truncar.
LLM_NUM_PREDICT: int = int(os.getenv("LLM_NUM_PREDICT", "2048"))

# --- Embeddings ---
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
# Metadatos que SI se incluyen en el texto que se vectoriza. Por defecto
# LlamaIndex anadia la ruta absoluta, la pagina y la categoria, y ese ruido
# degradaba la recuperacion (medido: 7/10 aciertos en top-10 frente a 10/10
# vectorizando solo nombre de fichero + texto).
EMBED_METADATA_KEYS: tuple[str, ...] = ("file_name",)
# Version del esquema de vectorizacion. Si cambia, el indice existente queda
# obsoleto y el lanzador lo reconstruye entero.
EMBED_SCHEME: str = f"v2:{EMBED_MODEL}:" + ",".join(EMBED_METADATA_KEYS)

# --- Recuperación ---
TOP_K: int = int(os.getenv("TOP_K", "10"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))

# --- Servidor ---
SERVER_HOST: str = os.getenv("SERVER_HOST", "127.0.0.1")
SERVER_PORT: int = int(os.getenv("SERVER_PORT", "8000"))


def describe() -> str:
    chroma_mode = (
        f"HTTP ({CHROMA_HTTP_HOST}:{CHROMA_HTTP_PORT})"
        if CHROMA_HTTP else f"LOCAL ({STORAGE_DIR})"
    )
    return (
        "Configuracion RAG:\n"
        f"  DATA_DIR      = {DATA_DIR}\n"
        f"  CHROMA        = {chroma_mode}\n"
        f"  OLLAMA_HOST   = {OLLAMA_HOST}\n"
        f"  LLM_MODEL     = {LLM_MODEL}\n"
        f"  EMBED_MODEL   = {EMBED_MODEL}\n"
        f"  TOP_K         = {TOP_K}\n"
        f"  CHUNK_SIZE    = {CHUNK_SIZE} (overlap {CHUNK_OVERLAP})\n"
    )


def get_chroma_client():
    """Devuelve un cliente Chroma (PersistentClient o HttpClient)."""
    import chromadb
    if CHROMA_HTTP:
        return chromadb.HttpClient(host=CHROMA_HTTP_HOST, port=CHROMA_HTTP_PORT)
    return chromadb.PersistentClient(path=str(STORAGE_DIR))
