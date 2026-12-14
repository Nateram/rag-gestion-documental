#!/usr/bin/env python3
"""Lanzador integral del sistema RAG.

Flujo:
  0. CLEANUP: para contenedores rag_ollama / rag_chromadb anteriores y mata
     cualquier uvicorn que estuviera escuchando en el puerto 8000.
  1. MODO DE EJECUCION: decide donde corre Ollama:
       a) Docker + GPU NVIDIA  (si Docker tiene runtime nvidia disponible)
       b) Docker CPU           (todo en contenedores, lento con modelos grandes)
       c) Nativo en el host    (usa Ollama de Windows; aprovecha GPU directamente)
     Se intenta autodetectar; el usuario puede forzar con --mode docker-gpu /
     docker-cpu / native.
  2. Comprueba que el modelo de embeddings (nomic-embed-text) este disponible;
     si no, lo descarga.
  3. Pregunta interactivamente al usuario que LLM quiere usar.
  4. Verifica que la coleccion vectorial tenga contenido; si no, ofrece reindexar.
  5. Lanza el servidor web (uvicorn) en primer plano.

Uso:
    python scripts/launch_all.py
    python scripts/launch_all.py --model llama3:latest
    python scripts/launch_all.py --mode docker-gpu        # forzar GPU en Docker
    python scripts/launch_all.py --mode docker-cpu        # forzar CPU en Docker
    python scripts/launch_all.py --mode native            # usar Ollama nativo
    python scripts/launch_all.py --reindex                # forzar reingesta
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx


# --------------------------------------------------------------------
# Filtro de Ctrl+C espureos.
#
# VS Code / la activacion automatica del venv / Windows Store Python pueden
# enviar SIGINT al proceso sin que el usuario lo pulse. Para evitar abortos
# accidentales, requerimos DOS Ctrl+C en menos de 1.5 segundos para abortar
# de verdad. Un Ctrl+C suelto se ignora con aviso visible.
# --------------------------------------------------------------------
_LAST_SIGINT_TS = [0.0]


def _sigint_handler(signum, frame):
    now = time.time()
    if now - _LAST_SIGINT_TS[0] < 1.5:
        print("\n\n  Doble Ctrl+C detectado. Cerrando.")
        sys.exit(130)
    _LAST_SIGINT_TS[0] = now
    print("\n  (Ctrl+C/SIGINT recibido pero IGNORADO. Pulsa Ctrl+C dos veces")
    print("   seguidas si realmente quieres abortar.)")


signal.signal(signal.SIGINT, _sigint_handler)
# En Windows, Ctrl+Break envia SIGBREAK. Lo dejamos como abort directo.
if hasattr(signal, "SIGBREAK"):
    signal.signal(signal.SIGBREAK, signal.default_int_handler)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EMBED_MODEL_DEFAULT = "nomic-embed-text"

# Sugerencias que se ofrecen al usuario si no tiene ningun LLM descargado.
SUGGESTED_LLMS = [
    "llama3",          # 8B q4_0, ~4.7 GB, ligero, default
    "llama3.1:8b",     # 8B q4_0, calidad media-alta
    "mistral:7b",      # 7B q4_0, alternativa ligera
    "gemma2:9b",       # 9B q4_0, alternativa de Google (~5.5 GB)
    "phi3:mini",       # 3.8B, muy pequeno (~2.3 GB)
]

# Modelos que necesitan mucha RAM cuando corren EN CPU (Docker sin GPU).
# Si hay GPU disponible, casi cualquiera cabe en una 5070 Ti (16 GB).
HEAVY_PATTERNS = ("q8_0", "q8", "fp16", "f16", "13b", "14b", "20b",
                  "27b", "30b", "34b", "65b", "70b", "72b")


def _looks_heavy(name: str) -> bool:
    n = name.lower()
    return any(p in n for p in HEAVY_PATTERNS)


def _run(cmd, **kw):
    print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, **kw)


def _step(n, msg):
    print(f"\n[{n}] {msg}")
    print("-" * 60)


# Patrones que VS Code (extension de Python) inyecta en stdin cuando activa
# automaticamente el entorno virtual. Los ignoramos para que no se cuelen
# como respuesta a nuestros prompts.
_IDE_NOISE = (
    "activate.ps1", "activate.bat", "set-executionpolicy",
    "scripts\\activate", "scripts/activate",
)


def _ask(prompt: str) -> str:
    """input() blindado: ignora la basura que VS Code mete en stdin."""
    while True:
        try:
            raw = input(prompt).strip()
        except EOFError:
            return ""
        if not raw:
            return ""
        low = raw.lower()
        if (raw.startswith(("(", "&", "$")) or
                any(p in low for p in _IDE_NOISE)):
            print(f"  (entrada ignorada del IDE: {raw[:80]}{'...' if len(raw) > 80 else ''})")
            continue
        return raw


# --------------------------------------------------------------------
# Sockets / puertos
# --------------------------------------------------------------------
def _port_in_use(port: int) -> bool:
    """True si el puerto local 'port' ya esta ocupado."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        try:
            s.connect(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _kill_port(port: int) -> None:
    """Mata cualquier proceso que tenga ocupado el puerto local 'port'.

    Es independiente del SO (Windows con netstat+taskkill / *nix con lsof).
    """
    if not _port_in_use(port):
        return
    print(f"  -> Liberando puerto {port} (proceso colgado de un lanzamiento previo)")
    if sys.platform.startswith("win"):
        r = subprocess.run(["netstat", "-ano"], capture_output=True, text=True)
        pids = set()
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 5 and f":{port}" in parts[1] and parts[3] == "LISTENING":
                pids.add(parts[4])
        for pid in pids:
            subprocess.run(["taskkill", "/F", "/PID", pid],
                           capture_output=True, text=True)
    else:
        subprocess.run(["fuser", "-k", f"{port}/tcp"],
                       capture_output=True, text=True)
    # Espera breve hasta que el SO libere el socket.
    for _ in range(10):
        if not _port_in_use(port):
            break
        time.sleep(0.3)


def _ollama_native_running() -> bool:
    """Detecta si hay un Ollama nativo del host respondiendo en 11434."""
    if not _port_in_use(11434):
        return False
    try:
        r = httpx.get("http://localhost:11434/api/tags", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return True


# --------------------------------------------------------------------
# Docker
# --------------------------------------------------------------------
def check_docker() -> bool:
    if not shutil.which("docker"):
        print("  AVISO: docker no esta instalado.")
        return False
    r = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if r.returncode != 0:
        print("  AVISO: Docker no esta corriendo.")
        return False
    print("  OK: docker disponible")
    return True


def docker_has_gpu() -> bool:
    """Indica si Docker tiene el runtime NVIDIA disponible (GPU passthrough)."""
    r = subprocess.run(
        ["docker", "info", "--format", "{{json .Runtimes}}"],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        return False
    return "nvidia" in (r.stdout or "").lower()


def cleanup_previous() -> None:
    """Para contenedores RAG anteriores y libera el puerto 8000."""
    print("\n[0] Limpiando instancias anteriores...")
    print("-" * 60)
    compose_file = ROOT / "docker-compose.yml"
    if shutil.which("docker") and compose_file.exists():
        # 'docker compose down' detiene y elimina rag_ollama + rag_chromadb.
        # Los datos persisten porque los volumenes son named volumes / bind mounts.
        subprocess.run(
            ["docker", "compose", "-f", str(compose_file),
             "down", "--remove-orphans"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        print("  -> Contenedores anteriores eliminados (si existian)")
    _kill_port(8000)
    print("  OK: entorno limpio")


# --------------------------------------------------------------------
# Eleccion de modo (Docker GPU / Docker CPU / Nativo)
# --------------------------------------------------------------------
def choose_mode(forced: str | None, docker_ok: bool) -> str:
    """Devuelve 'docker-gpu' | 'docker-cpu' | 'native'."""
    if forced:
        return forced

    has_gpu_docker = docker_ok and docker_has_gpu()
    native_running = _ollama_native_running()

    print("\n  Modos disponibles:")
    options = []
    if has_gpu_docker:
        print("    1. Docker + GPU NVIDIA  (recomendado - rapido y aislado)")
        options.append("docker-gpu")
    if docker_ok:
        n = len(options) + 1
        print(f"    {n}. Docker CPU            (sin GPU - lento con modelos grandes)")
        options.append("docker-cpu")
    if native_running or shutil.which("ollama"):
        n = len(options) + 1
        extra = "  (Ollama YA esta corriendo)" if native_running else ""
        print(f"    {n}. Nativo                {extra}")
        print("       (usa Ollama del host -> aprovecha GPU directamente)")
        options.append("native")

    if not options:
        print("\n  ERROR: no hay forma de arrancar el RAG (ni Docker ni Ollama nativo).")
        sys.exit(1)

    if not has_gpu_docker and "native" in options:
        print("\n  NOTA: tu Docker no tiene runtime NVIDIA. Si quieres GPU, instala")
        print("        NVIDIA Container Toolkit + Docker Desktop actualizado;")
        print("        mientras tanto, el modo 'Nativo' aprovecha tu RTX directamente.")

    while True:
        sel = _ask(f"\n  Elige modo [1-{len(options)}] (ENTER = 1): ")
        if not sel:
            sel = "1"
        if sel.isdigit() and 1 <= int(sel) <= len(options):
            return options[int(sel) - 1]
        print("  Opcion invalida.")


# --------------------------------------------------------------------
# Arranque de servicios
# --------------------------------------------------------------------
def start_services(mode: str, timeout: int = 180) -> tuple[bool, bool]:
    """Lanza los contenedores y/o usa servicios nativos segun el modo.

    Devuelve (chroma_ok, ollama_ok).
    """
    compose_file = ROOT / "docker-compose.yml"
    gpu_override = ROOT / "docker-compose.gpu.yml"

    if mode == "native":
        if not _ollama_native_running():
            print("  ERROR: no hay Ollama nativo corriendo. Inicia Ollama desde la")
            print("         bandeja del sistema (Windows) o `systemctl start ollama` (Linux).")
            return False, False
        print("  -> Usando Ollama NATIVO del host (aprovecha tu GPU directamente)")
        # Solo levantamos ChromaDB en Docker (mas ligero y aislado).
        if shutil.which("docker") and compose_file.exists():
            print("  -> Levantando ChromaDB en Docker...")
            r = _run(["docker", "compose", "-f", str(compose_file),
                      "up", "-d", "chromadb"], cwd=str(ROOT))
            if r.returncode != 0:
                print(f"  ERROR al lanzar ChromaDB (codigo {r.returncode})")
                return False, True
            chroma_ok = _wait_url("http://localhost:8001/api/v2/heartbeat",
                                   "ChromaDB", timeout)
            return chroma_ok, True
        print("  -> Sin Docker: Chroma se usara en modo LOCAL embebido")
        return False, True   # Chroma local embebido, Ollama nativo

    # ---- modo docker-cpu / docker-gpu ----
    # Si Ollama nativo esta en marcha bloqueara el puerto 11434.
    print("  Comprobando si hay un Ollama nativo en el puerto 11434...")
    if _ollama_native_running():
        print("  AVISO: hay un Ollama NATIVO escuchando en 11434. Hay que pararlo")
        print("         para que el contenedor pueda usar ese puerto.")
        print("         Windows: clic derecho en el icono de Ollama -> Quit Ollama")
        print("         Linux  : sudo systemctl stop ollama")
        _ask("  Pulsa ENTER cuando lo hayas parado... ")

    # Construir el comando de docker compose
    cmd = ["docker", "compose", "-f", str(compose_file)]
    if mode == "docker-gpu":
        if not gpu_override.exists():
            print(f"  AVISO: no se encuentra {gpu_override}. Sin GPU.")
        else:
            cmd += ["-f", str(gpu_override)]
            print("  -> Activando GPU NVIDIA en el contenedor de Ollama")
    cmd += ["up", "-d"]

    print("  (la primera ejecucion descarga imagenes; puede tardar varios minutos)")
    r = _run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        print(f"  ERROR al lanzar docker compose (codigo {r.returncode})")
        if mode == "docker-gpu":
            print("  -> Sugerencia: relanza con --mode docker-cpu si tu Docker no")
            print("     tiene NVIDIA Container Toolkit instalado.")
        return False, False

    chroma_ok = _wait_url("http://localhost:8001/api/v2/heartbeat",
                           "ChromaDB", timeout)
    ollama_ok = _wait_url("http://localhost:11434/api/tags",
                          "Ollama", timeout)
    return chroma_ok, ollama_ok


def _wait_url(url: str, name: str, timeout: int) -> bool:
    print(f"  Esperando {name} en {url} ...")
    for i in range(timeout):
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                print(f"  OK: {name} respondiendo (tras {i+1}s)")
                return True
        except Exception:
            pass
        time.sleep(1)
    print(f"  ERROR: {name} no respondio tras {timeout}s")
    return False


# --------------------------------------------------------------------
# Ollama
# --------------------------------------------------------------------
def ollama_list_models(host: str) -> list[str]:
    try:
        r = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=5.0)
        r.raise_for_status()
        return sorted({m["name"] for m in r.json().get("models", [])
                       if "name" in m})
    except Exception as exc:
        print(f"  ERROR: no se pudo contactar con Ollama en {host}: {exc}")
        return []


def ollama_pull(model: str, mode: str) -> bool:
    if mode.startswith("docker"):
        print(f"  Descargando '{model}' dentro del contenedor Ollama...")
        r = _run(["docker", "compose", "exec", "-T", "ollama",
                  "ollama", "pull", model], cwd=str(ROOT))
    else:
        print(f"  Descargando '{model}' via ollama CLI...")
        r = _run(["ollama", "pull", model])
    return r.returncode == 0


# --------------------------------------------------------------------
# Seleccion interactiva del LLM
# --------------------------------------------------------------------
def is_embedding_model(name: str) -> bool:
    n = name.lower()
    return "embed" in n or "embedding" in n


def ask_user_for_llm(available: list[str], mode: str) -> str:
    """Pregunta al usuario que LLM usar. Si elige uno no descargado, lo descarga."""
    llm_local = [m for m in available if not is_embedding_model(m)]
    has_gpu = (mode == "docker-gpu") or (mode == "native")

    print("\n  --- LLMs ya descargados en Ollama ---")
    if llm_local:
        for i, m in enumerate(llm_local, start=1):
            heavy_tag = "  [pesado]" if _looks_heavy(m) else ""
            print(f"    {i:>2}. {m}{heavy_tag}")
    else:
        print("    (ninguno)")

    print("\n  --- Sugerencias para descargar (si quieres uno nuevo) ---")
    for j, m in enumerate(SUGGESTED_LLMS, start=len(llm_local) + 1):
        if m not in llm_local:
            print(f"    {j:>2}. {m}  (se descargara si lo eliges)")

    print("\n  Tambien puedes escribir el nombre exacto de cualquier otro modelo")
    print("  (por ejemplo 'qwen2.5:7b' o 'llama3.2:1b').")
    if has_gpu:
        print("  (Tienes GPU disponible -> puedes elegir modelos pesados sin miedo)")

    while True:
        choice = _ask("\n  Elige numero o escribe el nombre del modelo: ")
        if not choice:
            continue
        if choice.isdigit():
            idx = int(choice)
            todos = llm_local + [m for m in SUGGESTED_LLMS if m not in llm_local]
            if 1 <= idx <= len(todos):
                elegido = todos[idx - 1]
                break
            print("  Numero fuera de rango.")
            continue
        elegido = choice
        break

    # Si NO hay GPU y el modelo es grande, avisamos.
    if _looks_heavy(elegido) and not has_gpu:
        print(f"\n  AVISO: '{elegido}' es un modelo grande sin GPU disponible.")
        print("         Puede necesitar >10 GB de RAM. Si el llama-server se queda")
        print("         sin memoria veras: 'signal: killed (status code: 500)'.")
        print("         Modelos seguros sin GPU: llama3:latest, mistral:7b, phi3:mini.")
        resp = _ask("  Continuar igualmente? [s/N]: ").lower()
        if resp not in ("s", "si", "y", "yes"):
            print("  Cancelado. Vuelve a elegir.")
            return ask_user_for_llm(available, mode)

    if elegido not in available:
        print(f"\n  El modelo '{elegido}' no esta descargado todavia.")
        confirm = _ask("  Descargarlo ahora? [S/n]: ").lower()
        if confirm in ("", "s", "si", "y", "yes"):
            if not ollama_pull(elegido, mode):
                print("  ERROR: la descarga fallo. Aborto.")
                sys.exit(1)
        else:
            print("  Aborto: no se puede usar un modelo no descargado.")
            sys.exit(1)
    else:
        print(f"  OK: '{elegido}' ya esta descargado.")
    return elegido


def ensure_embed_model(available: list[str], mode: str) -> str:
    em = os.environ.get("EMBED_MODEL", EMBED_MODEL_DEFAULT)
    if any(a.startswith(em) for a in available):
        print(f"  OK: modelo de embeddings '{em}' disponible.")
        return em
    print(f"  Falta el modelo de embeddings '{em}'. Descargando...")
    if not ollama_pull(em, mode):
        print("  ERROR: no se pudo descargar el modelo de embeddings.")
        sys.exit(1)
    return em


# --------------------------------------------------------------------
# Indexacion
# --------------------------------------------------------------------
def collection_size() -> int:
    try:
        from src import config as cfg
        client = cfg.get_chroma_client()
        col = client.get_or_create_collection(name=cfg.CHROMA_COLLECTION)
        return col.count()
    except Exception as exc:
        print(f"  AVISO: no se pudo contar la coleccion ({exc})")
        return -1


def index_status() -> dict | None:
    """Compara los PDFs en disco con los indexados (None si no se puede)."""
    try:
        from src.ingest import index_status as _status
        return _status()
    except Exception as exc:
        print(f"  AVISO: no se pudo comprobar el indice ({exc})")
        return None


def run_sync() -> bool:
    return _run([sys.executable, "-m", "src.ingest", "--sync"], cwd=str(ROOT)).returncode == 0


def run_ingest(reset: bool = False) -> bool:
    cmd = [sys.executable, "-m", "src.ingest"]
    if reset:
        cmd.append("--reset")
    return _run(cmd, cwd=str(ROOT)).returncode == 0


def run_server() -> None:
    print("\n  Lanzando servidor web... Ctrl+C para parar.")
    print("  Abre: http://localhost:8000")
    print("-" * 60)
    subprocess.run([sys.executable, "-m", "src.server"], cwd=str(ROOT))


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Lanzador integral del RAG")
    p.add_argument("--model", default=None,
                   help="Modelo LLM (omite el prompt interactivo)")
    p.add_argument("--mode", default=None,
                   choices=["docker-gpu", "docker-cpu", "native"],
                   help="Modo de ejecucion (autodetecta si no se indica)")
    p.add_argument("--no-docker", action="store_true",
                   help="Equivalente a --mode native")
    p.add_argument("--reindex", action="store_true",
                   help="Forzar reingesta antes de arrancar")
    p.add_argument("--no-cleanup", action="store_true",
                   help="Saltarse el paso de limpieza previa")
    args = p.parse_args()

    if args.no_docker:
        args.mode = "native"

    print("==========================================================")
    print("  Sistema RAG Empresarial - Lanzador integral")
    print("==========================================================")

    # 0) Limpieza previa
    if not args.no_cleanup:
        cleanup_previous()

    docker_ok = check_docker()

    # 1) Modo de ejecucion
    _step(1, "Seleccion del modo de ejecucion")
    mode = choose_mode(args.mode, docker_ok)
    print(f"  -> Modo elegido: {mode}")

    # 2) Arranque de servicios
    _step(2, "Arrancando servicios...")
    chroma_ok, ollama_ok = start_services(mode)

    if not ollama_ok:
        print("\n  ERROR: Ollama no respondio. Aborto.")
        sys.exit(1)
    if chroma_ok:
        os.environ["CHROMA_HTTP"] = "true"
        os.environ["CHROMA_HTTP_HOST"] = "localhost"
        os.environ["CHROMA_HTTP_PORT"] = "8001"
    else:
        print("  -> Chroma no esta en HTTP; se usa la BD vectorial LOCAL embebida.")
        os.environ["CHROMA_HTTP"] = "false"

    # 3) Embeddings
    _step(3, "Comprobando modelo de embeddings...")
    ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    available = ollama_list_models(ollama_host)
    em = ensure_embed_model(available, mode)
    os.environ["EMBED_MODEL"] = em
    available = ollama_list_models(ollama_host)

    # 4) Eleccion del LLM
    _step(4, "Seleccion del LLM a utilizar")
    if args.model:
        if args.model not in available and not ollama_pull(args.model, mode):
            print("  ERROR: la descarga fallo.")
            sys.exit(1)
        chosen = args.model
    else:
        chosen = ask_user_for_llm(available, mode)
    os.environ["LLM_MODEL"] = chosen
    print(f"\n  -> LLM_MODEL   = {chosen}")
    print(f"  -> EMBED_MODEL = {em}")
    print(f"  -> MODO        = {mode}")

    # 5) Indice
    _step(5, "Verificando indice vectorial...")
    n = collection_size()
    if n <= 0 or args.reindex:
        print(f"  Coleccion vacia o reindex forzado (chunks={n}).")
        if not run_ingest(reset=args.reindex):
            print("\nABORTO: la ingesta fallo.")
            sys.exit(1)
    else:
        # Antes solo se indexaba si la coleccion estaba vacia: los PDFs
        # anadidos despues (p. ej. los 12 contratos) nunca llegaban al indice.
        st = index_status()
        if st is None:
            print(f"  OK: {n} chunks ya indexados (no se pudo comparar con el disco)")
        elif st.get("obsolete"):
            print("  El indice se creo con una forma de vectorizar antigua "
                  f"({st.get('scheme')!r}); se reconstruye entero.")
            if not run_ingest(reset=True):
                print("\nABORTO: la reindexacion fallo.")
                sys.exit(1)
        elif st["missing"] or st["extra"] or st.get("changed"):
            print(f"  Indice desactualizado: {len(st['missing'])} PDFs sin indexar, "
                  f"{len(st.get('changed', []))} modificados, "
                  f"{len(st['extra'])} ficheros indexados que ya no existen.")
            for m in st["missing"][:15]:
                print(f"     + {m}")
            if not run_sync():
                print("\nABORTO: la sincronizacion del indice fallo.")
                sys.exit(1)
        else:
            print(f"  OK: {n} chunks; todos los PDFs del corpus estan indexados")

    # 6) Servidor
    _step(6, "Arrancando servidor web...")
    run_server()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Interrumpido por el usuario (Ctrl+C).")
        print("  Para arrancar de nuevo: python proyecto\\scripts\\launch_all.py")
        sys.exit(130)
