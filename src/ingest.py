"""Pipeline de ingesta de documentos.

Lee todos los PDFs de :data:`config.DATA_DIR`, los fragmenta y los indexa
en una colección persistente de ChromaDB usando *embeddings* generados
por Ollama (modelo configurable en :data:`config.EMBED_MODEL`).

Uso:
    python -m src.ingest                 # usa la configuración por defecto
    python -m src.ingest --data-dir X    # indexa otra carpeta
    python -m src.ingest --reset         # borra el índice antes de indexar
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from . import config


def _build_embedding_model() -> OllamaEmbedding:
    """Crea el modelo de embeddings servido por Ollama."""
    print(f"[ingest] Usando embeddings (Ollama): {config.EMBED_MODEL}")
    return OllamaEmbedding(
        model_name=config.EMBED_MODEL,
        base_url=config.OLLAMA_HOST,
    )


def _get_chroma_collection(reset: bool = False):
    """Devuelve (vector_store, collection) ya creados/reseteados.

    Devolvemos tambien la coleccion cruda de Chroma para poder consultar
    .count() despues sin depender de atributos privados de LlamaIndex.
    """
    client = config.get_chroma_client()

    if reset:
        try:
            print(f"[ingest] Borrando coleccion '{config.CHROMA_COLLECTION}' (reset)...")
            client.delete_collection(name=config.CHROMA_COLLECTION)
        except Exception as exc:
            print(f"[ingest] (no habia coleccion previa: {exc})")
        # Y si el storage local existe (modo embebido), tambien lo borramos.
        if not config.CHROMA_HTTP and config.STORAGE_DIR.exists():
            print(f"[ingest] Borrando indice local en {config.STORAGE_DIR}")
            shutil.rmtree(config.STORAGE_DIR)
            config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    collection = client.get_or_create_collection(name=config.CHROMA_COLLECTION)
    return ChromaVectorStore(chroma_collection=collection), collection


def _load_documents(data_dir: Path) -> list:
    """Carga recursivamente todos los PDFs de ``data_dir``."""
    if not data_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta de datos: {data_dir}")

    print(f"[ingest] Leyendo PDFs desde {data_dir}")
    reader = SimpleDirectoryReader(
        input_dir=str(data_dir),
        required_exts=[".pdf"],
        recursive=True,
        filename_as_id=True,
    )
    documents = reader.load_data()

    # Enriquecemos los metadatos con el path relativo (util para la UI)
    for doc in documents:
        file_path = doc.metadata.get("file_path") or doc.metadata.get("filename", "")
        if file_path:
            try:
                rel = Path(file_path).resolve().relative_to(data_dir.resolve())
                doc.metadata["relative_path"] = str(rel)
                doc.metadata["categoria"] = rel.parts[0] if rel.parts else "raiz"
            except ValueError:
                doc.metadata["relative_path"] = file_path
                doc.metadata["categoria"] = "raiz"

    print(f"[ingest] {len(documents)} paginas/documentos cargados")
    return documents


def ingest(data_dir: Path | None = None, reset: bool = False) -> int:
    """Indexa todos los PDFs y devuelve el numero de nodos creados."""
    data_dir = data_dir or config.DATA_DIR

    Settings.embed_model = _build_embedding_model()
    Settings.llm = None  # No usamos LLM en la fase de ingesta
    Settings.node_parser = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )

    documents = _load_documents(data_dir)
    if not documents:
        print("[ingest] No se ha encontrado ningun PDF. Saliendo.")
        return 0

    vector_store, collection = _get_chroma_collection(reset=reset)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("[ingest] Creando indice vectorial (esto puede tardar)...")
    t0 = time.time()
    _ = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True,
    )
    dt = time.time() - t0

    # Contamos directamente sobre la coleccion de Chroma (estable, no usa
    # atributos privados de LlamaIndex).
    n_nodes = collection.count()
    print(
        f"[ingest] OK: {len(documents)} documentos, {n_nodes} chunks indexados en {dt:.1f}s"
    )
    return n_nodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta de documentos para el RAG")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Carpeta con los PDFs (por defecto, la configurada en config.py)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Borrar el indice existente antes de empezar",
    )
    args = parser.parse_args()

    print(config.describe())
    n = ingest(data_dir=args.data_dir, reset=args.reset)
    sys.exit(0 if n > 0 else 1)


if __name__ == "__main__":
    main()
