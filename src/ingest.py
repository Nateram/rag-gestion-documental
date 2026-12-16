"""Pipeline de ingesta de documentos.

Lee todos los PDFs de :data:`config.DATA_DIR`, los fragmenta y los indexa
en una colección persistente de ChromaDB usando *embeddings* generados
por Ollama (modelo configurable en :data:`config.EMBED_MODEL`).

Uso:
    python -m src.ingest                 # usa la configuración por defecto
    python -m src.ingest --data-dir X    # indexa otra carpeta
    python -m src.ingest --reset         # borra el índice antes de indexar
    python -m src.ingest --sync          # indexa solo los PDFs nuevos (y retira los borrados)
    python -m src.ingest --status        # dice si el índice está al día
"""
from __future__ import annotations

import argparse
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
        # NOTA: antes tambien se borraba la carpeta del indice local con
        # shutil.rmtree. Con el cliente de Chroma ya abierto en este proceso,
        # lo escrito despues se perdia (indice vacio o incompleto). Borrar la
        # coleccion es suficiente: Chroma elimina sus propios ficheros.

    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION,
        metadata={"embed_scheme": config.EMBED_SCHEME},  # solo se aplica al crearla
    )
    if collection.count() == 0 and (collection.metadata or {}).get("embed_scheme") != config.EMBED_SCHEME:
        collection.modify(metadata={"embed_scheme": config.EMBED_SCHEME})
    return ChromaVectorStore(chroma_collection=collection), collection


def prepare_for_embedding(doc) -> None:
    """Deja fuera del texto vectorizado todos los metadatos salvo EMBED_METADATA_KEYS.

    Los metadatos se siguen guardando (sirven para citar y filtrar); solo
    se excluyen del calculo del embedding. Los nodos heredan esta lista.
    """
    excluded = [k for k in doc.metadata if k not in config.EMBED_METADATA_KEYS]
    doc.excluded_embed_metadata_keys = excluded
    doc.excluded_llm_metadata_keys = excluded


def _load_documents(data_dir: Path, only: list[Path] | None = None) -> list:
    """Carga los PDFs de ``data_dir`` (todos, o solo los de ``only``)."""
    if not data_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta de datos: {data_dir}")

    if only:
        print(f"[ingest] Leyendo {len(only)} PDFs nuevos de {data_dir}")
        reader = SimpleDirectoryReader(
            input_files=[str(p) for p in only],
            filename_as_id=True,
        )
    else:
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
        prepare_for_embedding(doc)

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


def _norm_rel(p: str) -> str:
    return p.replace("\\", "/")


def disk_pdfs(data_dir: Path | None = None) -> dict[str, Path]:
    """PDFs presentes en disco: {ruta relativa normalizada: ruta absoluta}."""
    data_dir = (data_dir or config.DATA_DIR).resolve()
    return {
        _norm_rel(str(p.resolve().relative_to(data_dir))): p
        for p in data_dir.rglob("*.pdf")
    }


def indexed_pdfs(collection) -> dict[str, str]:
    """PDFs del corpus presentes en el indice: {ruta normalizada: ruta tal cual se guardo}.

    Excluye los PDFs subidos en la sesion (prefijo ``_session/``).
    """
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    out: dict[str, str] = {}
    for m in metas:
        rel = (m or {}).get("relative_path")
        if rel and not (m or {}).get("is_session_upload"):
            out[_norm_rel(rel)] = rel
    return out


def changed_pdfs(collection, on_disk: dict[str, Path]) -> list[str]:
    """PDFs indexados cuyo tamaño en disco ya no coincide con el indexado (modificados)."""
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    sizes: dict[str, int] = {}
    for m in metas:
        rel, size = (m or {}).get("relative_path"), (m or {}).get("file_size")
        if rel and size is not None and not (m or {}).get("is_session_upload"):
            sizes[_norm_rel(rel)] = int(size)
    return sorted(k for k, size in sizes.items()
                  if k in on_disk and on_disk[k].stat().st_size != size)


def index_status(data_dir: Path | None = None) -> dict:
    """Compara el indice con los PDFs en disco.

    Devuelve ``{"chunks": n, "missing": [...], "extra": [...]}`` donde
    *missing* son PDFs en disco que no estan indexados y *extra* son
    ficheros indexados que ya no existen en disco.
    """
    client = config.get_chroma_client()
    on_disk = disk_pdfs(data_dir)
    try:
        collection = client.get_collection(name=config.CHROMA_COLLECTION)
    except Exception:   # aun no existe: no la creamos aqui (perderia la marca de esquema)
        return {"chunks": 0, "missing": sorted(on_disk), "extra": [], "changed": [],
                "obsolete": False, "scheme": None}
    in_index = indexed_pdfs(collection)
    scheme = (collection.metadata or {}).get("embed_scheme")
    return {
        "chunks": collection.count(),
        "missing": sorted(set(on_disk) - set(in_index)),
        "extra": sorted(set(in_index) - set(on_disk)),
        "changed": changed_pdfs(collection, on_disk),
        # Indice construido con otra forma de vectorizar: hay que rehacerlo entero.
        "obsolete": collection.count() > 0 and scheme != config.EMBED_SCHEME,
        "scheme": scheme,
    }


def sync(data_dir: Path | None = None) -> dict:
    """Ingesta incremental: indexa los PDFs nuevos y retira los que ya no existen.

    Evita tener que reindexar todo el corpus cuando se anaden documentos
    (p. ej. los contratos) despues de la primera ingesta.
    """
    data_dir = data_dir or config.DATA_DIR
    if index_status(data_dir)["obsolete"]:
        print("[ingest] El indice se creo con otra forma de vectorizar: se reconstruye entero")
        n = ingest(data_dir=data_dir, reset=True)
        return {"added": ["(reindexado completo)"], "removed": [], "chunks": n}
    Settings.embed_model = _build_embedding_model()
    Settings.llm = None
    Settings.node_parser = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
    )
    vector_store, collection = _get_chroma_collection(reset=False)
    on_disk = disk_pdfs(data_dir)
    in_index = indexed_pdfs(collection)
    changed = changed_pdfs(collection, on_disk)
    missing = sorted((set(on_disk) - set(in_index)) | set(changed))
    extra = sorted(set(in_index) - set(on_disk))

    if extra:
        print(f"[ingest] Retirando {len(extra)} ficheros que ya no estan en disco")
        collection.delete(where={"relative_path": {"$in": [in_index[e] for e in extra]}})
    if changed:
        print(f"[ingest] {len(changed)} PDFs modificados: se reindexan")
        collection.delete(where={"relative_path": {"$in": [in_index[c] for c in changed]}})
    if missing:
        for m in missing:
            print(f"[ingest]   + {m}")
        documents = _load_documents(data_dir, only=[on_disk[m] for m in missing])
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        t0 = time.time()
        VectorStoreIndex.from_documents(documents, storage_context=storage_context, show_progress=True)
        print(f"[ingest] {len(missing)} PDFs anadidos en {time.time() - t0:.1f}s")
    if not missing and not extra:
        print("[ingest] El indice ya estaba al dia")
    print(f"[ingest] Total: {collection.count()} chunks de {len(disk_pdfs(data_dir))} PDFs")
    return {"added": missing, "removed": extra, "chunks": collection.count()}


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
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Indexar solo los PDFs que faltan y retirar los que ya no existen",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Mostrar si el indice esta al dia respecto a los PDFs en disco",
    )
    args = parser.parse_args()

    print(config.describe())
    if args.status:
        st = index_status(args.data_dir)
        print(f"[ingest] {st['chunks']} chunks indexados")
        print(f"[ingest] PDFs sin indexar: {len(st['missing'])}")
        for m in st["missing"]:
            print(f"           - {m}")
        print(f"[ingest] Ficheros indexados que ya no existen: {len(st['extra'])}")
        print(f"[ingest] PDFs modificados desde que se indexaron: {len(st['changed'])}")
        for c in st["changed"]:
            print(f"           ~ {c}")
        print(f"[ingest] Esquema de vectorizacion: {st['scheme']!r} "
              f"({'OBSOLETO, hay que reindexar' if st['obsolete'] else 'al dia'})")
        sys.exit(0 if not (st["missing"] or st["extra"] or st["changed"] or st["obsolete"]) else 2)
    if args.sync:
        res = sync(args.data_dir)
        sys.exit(0 if res["chunks"] > 0 else 1)
    n = ingest(data_dir=args.data_dir, reset=args.reset)
    sys.exit(0 if n > 0 else 1)


if __name__ == "__main__":
    main()
