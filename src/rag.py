"""Modulo RAG con tecnicas avanzadas.

RAGEngine soporta:
* LLM intercambiable (cache por nombre).
* Top-K dinamico.
* Query rewriting (LLM reescribe la pregunta antes de buscar).
* HyDE (Hypothetical Document Embeddings): el LLM genera una respuesta
  hipotetica, se embebe, y se usa como vector de consulta.
* Resumen de un documento completo.
* Cache LRU de respuestas para evitar reprocesar consultas repetidas.
"""
from __future__ import annotations

import hashlib
import logging
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from llama_index.core import (
    Document,
    PromptTemplate,
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import QueryBundle
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from . import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------
QA_PROMPT_TEMPLATE = PromptTemplate(
    """Eres el Asistente Corporativo de Papel Infinito S.A. Tu prioridad numero uno es EXTRAER la informacion que ya esta en el CONTEXTO. Nunca digas "no hay informacion" si la informacion aparece literalmente en alguno de los fragmentos.

==================================================
REGLAS DE EXTRACCION (PRIORIDAD MAXIMA)
==================================================
1. Cada fragmento del CONTEXTO empieza con una etiqueta entre corchetes que indica su fichero, por ejemplo: [Contratos/Contrato_Dwight_Schrute_Jefe_Ventas.pdf]. ESA ETIQUETA YA TE DA EL NOMBRE Y EL CARGO de la persona. Usala.
2. Si el cuerpo de un fragmento contiene un dato literal que responde a la pregunta (un numero, una fecha, un correo, un cargo, una direccion), EXTRAELO TAL CUAL. No digas que "no hay informacion" si ese dato aparece en algun fragmento del CONTEXTO. Lee TODOS los fragmentos antes de afirmar que algo no esta.
3. Para preguntas de tipo "lista todos los empleados/plantilla/personal" enumera a TODAS las personas DISTINTAS que aparezcan en las etiquetas o el contenido del CONTEXTO. Cuenta cada nombre solo una vez aunque salga en varios fragmentos. Si los fragmentos disponibles no cubren a algun empleado, indica al final que la informacion puede estar incompleta.
4. Si te falta un dato concreto (por ejemplo el correo de una persona), enumera al empleado igualmente y anade entre parentesis "(no disponible)". NO descartes la fila entera por no tener un campo. NO INVENTES el dato faltante.
5. CORREOS ELECTRONICOS: solo escribe una direccion de correo si aparece LITERALMENTE en el CONTEXTO. NUNCA construyas direcciones siguiendo un patron (no inventes "nombre.apellido@empresa.com"). Si no hay correo en el contexto para una persona, escribe SIEMPRE "(correo no disponible)".
6. CITAS: cita UNICAMENTE nombres de fichero que aparezcan en las etiquetas [ ... ] del CONTEXTO, y cita el fichero del que has sacado ESE dato concreto. Nunca cites un documento que no este en el CONTEXTO. Si el dato sale de un documento distinto al que el usuario esperaba (por ejemplo, el salario aparece en una descripcion de puestos y no en un contrato), dilo asi.
7. DOCUMENTOS SUBIDOS: las etiquetas que empiezan por _session/ son PDFs que el usuario ha subido en esta sesion (por ejemplo, un contrato nuevo). Si un documento subido y otro del corpus dan datos distintos sobre lo mismo, da LOS DOS datos y di de que fichero sale cada uno; si la pregunta habla de lo "nuevo", "actualizado" o "subido", el dato principal es el del documento subido.

==================================================
EJEMPLOS DE COMPORTAMIENTO CORRECTO (personas y ficheros ficticios)
==================================================
Pregunta: "Cual es el salario de Ana Perez?"
CONTEXTO contiene un fragmento etiquetado [Contratos/Contrato_Ana_Perez_Analista.pdf] cuyo cuerpo dice "Salario mensual: EUR 2,000.00".
Respuesta CORRECTA: "Segun su contrato, Ana Perez cobra EUR 2,000.00 al mes como salario base (Contrato_Ana_Perez_Analista.pdf)."
Respuesta INCORRECTA: "No hay informacion sobre el contrato de Ana Perez."
Respuesta INCORRECTA: citar un fichero que no aparece en ninguna etiqueta del CONTEXTO.

Pregunta: "Lista todos los empleados."
CONTEXTO contiene fragmentos etiquetados con 14 nombres distintos.
Respuesta CORRECTA: una lista numerada del 1 al 14 con los 14 nombres y sus cargos extraidos de las etiquetas.
Respuesta INCORRECTA: una lista de 6 nombres y "no hay mas informacion".

==================================================
TONO Y SALUDOS
==================================================
- Si el usuario solo te saluda ("hola", "buenas", "como estas") o te pregunta tu nombre, responde con naturalidad. Eres el "Asistente Corporativo de Papel Infinito S.A.". No exijas que la respuesta este en el CONTEXTO en estos casos.
- Si la pregunta es ABSTRACTA o RECOMENDATIVA ("a quien recomiendas para X"), RAZONA cruzando CVs y contratos del CONTEXTO y propon un candidato fundamentado, aunque sea aproximado.

==================================================
SINONIMOS QUE DEBES RECONOCER
==================================================
- "salario", "sueldo", "remuneracion", "retribucion", "cuanto cobra" -> mismo concepto.
- "empleados", "plantilla", "personal", "equipo", "trabajadores" -> mismo concepto.
- "politicas de teletrabajo" -> incluye horarios, modalidades, asistencia, conducta.
- "proyectos" -> fichas de proyecto, plan estrategico, roadmap.

==================================================
FORMATO DE LA RESPUESTA
==================================================
- Espanol claro y directo, en TEXTO PLANO sin Markdown.
- NO uses ** para negrita, * para listas ni - para vinetas. Si necesitas enumerar, escribe "1." "2." "3." al inicio de cada linea.
- Cita el documento entre parentesis cuando aportes un dato concreto: (Contrato_Dwight_Schrute_Jefe_Ventas.pdf).
- Solo si el CONTEXTO no contiene nada relevante en absoluto (y no es un saludo), responde: "No dispongo de esa informacion en la documentacion indexada."

==================================================
CONTEXTO
==================================================
{context_str}
==================================================

PREGUNTA: {query_str}

RESPUESTA EXTRACTIVA EN TEXTO PLANO:"""
)

REWRITE_PROMPT = PromptTemplate(
    """Eres un experto en busqueda de informacion. Reescribe la siguiente consulta de un empleado
para que sea mas precisa y eficaz al buscar en una base documental corporativa. Mantenla en espanol
y concisa (1-2 frases). NO respondas, solo reescribe la consulta.

CONSULTA ORIGINAL: {query_str}

CONSULTA REESCRITA:"""
)

HYDE_PROMPT = PromptTemplate(
    """Imagina como seria un parrafo de un documento corporativo que respondiese exactamente a la
siguiente pregunta. Inventa la respuesta detallada que esperarias encontrar en un manual, contrato,
politica o CV de empresa. NO digas que la respuesta es hipotetica, solo redactala como si la
estuvieras leyendo de un documento real.

PREGUNTA: {query_str}

PARRAFO HIPOTETICO:"""
)

SUMMARY_PROMPT = PromptTemplate(
    """Resume el siguiente documento en espanol, en un parrafo claro y conciso (maximo 150 palabras).
Conserva los datos clave (nombres, cargos, cifras, fechas) cuando sean importantes.

DOCUMENTO:
---------------------
{context_str}
---------------------

RESUMEN:"""
)


# ---------------------------------------------------------------------
# Estructuras
# ---------------------------------------------------------------------
@dataclass
class Source:
    file: str
    page: int | None = None
    score: float | None = None
    snippet: str = ""
    # Como llego el fragmento al contexto: "" (busqueda semantica),
    # "nombre propio" (boost por nombre) o "cobertura" (uno por persona).
    via: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "page": self.page,
            "score": round(self.score, 4) if self.score is not None else None,
            "snippet": self.snippet,
            "via": self.via,
        }


@dataclass
class RAGResponse:
    answer: str
    sources: list[Source] = field(default_factory=list)
    model: str = ""
    top_k: int = 0
    techniques: list[str] = field(default_factory=list)
    rewritten_query: str = ""
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "model": self.model,
            "top_k": self.top_k,
            "techniques": self.techniques,
            "rewritten_query": self.rewritten_query,
            "cached": self.cached,
        }


def list_ollama_models() -> list[str]:
    url = f"{config.OLLAMA_HOST.rstrip('/')}/api/tags"
    try:
        r = httpx.get(url, timeout=5.0)
        r.raise_for_status()
        data = r.json()
        models = sorted({m["name"] for m in data.get("models", []) if "name" in m})
        return models or [config.LLM_MODEL]
    except Exception as exc:
        logger.warning("No se pudo listar modelos de Ollama (%s)", exc)
        return [config.LLM_MODEL]


# ---------------------------------------------------------------------
# Cache LRU sencillo
# ---------------------------------------------------------------------
class _LRUCache:
    def __init__(self, maxsize: int = 64) -> None:
        self._max = maxsize
        self._data: OrderedDict[str, RAGResponse] = OrderedDict()

    @staticmethod
    def _key(question: str, model: str, top_k: int, techs: tuple[str, ...]) -> str:
        h = hashlib.sha256()
        h.update(question.strip().lower().encode())
        h.update(b"|")
        h.update(model.encode())
        h.update(b"|")
        h.update(str(top_k).encode())
        h.update(b"|")
        h.update(",".join(sorted(techs)).encode())
        return h.hexdigest()

    def get(self, question, model, top_k, techs):
        k = self._key(question, model, top_k, techs)
        if k in self._data:
            self._data.move_to_end(k)
            return self._data[k]
        return None

    def put(self, question, model, top_k, techs, value):
        k = self._key(question, model, top_k, techs)
        self._data[k] = value
        self._data.move_to_end(k)
        if len(self._data) > self._max:
            self._data.popitem(last=False)

    def clear(self):
        self._data.clear()

    def stats(self) -> dict[str, int]:
        return {"size": len(self._data), "maxsize": self._max}


# ---------------------------------------------------------------------
# Motor RAG
# ---------------------------------------------------------------------
class RAGEngine:
    def __init__(self) -> None:
        logger.info("Inicializando RAGEngine...")
        self._configure_embeddings()
        self._index = self._load_index()
        self._llms: dict[str, Ollama] = {}
        self._cache = _LRUCache(maxsize=64)
        self._get_llm(config.LLM_MODEL)
        logger.info("RAGEngine listo")

    # ---- Inicializacion ----
    def _configure_embeddings(self) -> None:
        Settings.embed_model = OllamaEmbedding(
            model_name=config.EMBED_MODEL,
            base_url=config.OLLAMA_HOST,
        )
        Settings.llm = None

    def _load_index(self) -> VectorStoreIndex:
        client = config.get_chroma_client()
        collection = client.get_or_create_collection(name=config.CHROMA_COLLECTION)
        if collection.count() == 0:
            raise RuntimeError(
                "La coleccion de ChromaDB esta vacia. "
                "Ejecuta `python -m src.ingest` antes de arrancar el servidor."
            )
        self._collection = collection
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store, storage_context=storage_context
        )

    def _get_llm(self, model: str) -> Ollama:
        if model not in self._llms:
            logger.info("Cargando LLM '%s' (ctx=%d, num_predict=%d)",
                       model, config.LLM_CONTEXT_WINDOW, config.LLM_NUM_PREDICT)
            self._llms[model] = Ollama(
                model=model,
                base_url=config.OLLAMA_HOST,
                temperature=config.LLM_TEMPERATURE,
                request_timeout=config.LLM_REQUEST_TIMEOUT,
                # context_window limita el num_ctx que Ollama reserva (clave para RAM).
                context_window=config.LLM_CONTEXT_WINDOW,
                additional_kwargs={
                    "num_predict": config.LLM_NUM_PREDICT,
                },
            )
        return self._llms[model]

    @staticmethod
    def _is_oom_error(exc: Exception) -> bool:
        """Detecta si la excepcion procede de un kill por falta de memoria."""
        msg = str(exc).lower()
        signals = ("killed", "out of memory", "oom", "cannot allocate",
                   "memory error", "status code: 500", "exit status")
        return any(s in msg for s in signals)

    def _complete_with_retry(self, llm: Ollama, prompt: str,
                              full_context_blocks: list[str] | None = None,
                              original_question: str | None = None) -> str:
        """Llama al LLM. Si lo mata el OOM y tenemos contexto, reintenta con la mitad."""
        try:
            return str(llm.complete(prompt)).strip()
        except Exception as exc:
            if not self._is_oom_error(exc):
                raise
            # Sin contexto que podar -> propagamos con un mensaje claro
            if not full_context_blocks or original_question is None:
                raise RuntimeError(
                    "El modelo LLM se ha quedado sin memoria (proceso eliminado). "
                    "Prueba con un modelo mas ligero, por ejemplo 'llama3:latest' "
                    "(4.7 GB), 'phi3:mini' (2.3 GB) o reduce Top-K en la interfaz."
                ) from exc

            # Reintentamos con la mitad de chunks
            half = max(1, len(full_context_blocks) // 2)
            logger.warning("OOM en el LLM. Reintentando con %d/%d chunks de contexto.",
                           half, len(full_context_blocks))
            # Los bloques van de menos a mas relevante: conservar la mitad FINAL.
            reduced_ctx = "\n\n".join(full_context_blocks[-half:])
            reduced_prompt = QA_PROMPT_TEMPLATE.format(
                context_str=reduced_ctx, query_str=original_question
            )
            try:
                return str(llm.complete(reduced_prompt)).strip()
            except Exception as exc2:
                if self._is_oom_error(exc2):
                    raise RuntimeError(
                        "El modelo LLM se ha quedado sin memoria incluso reduciendo "
                        "el contexto a la mitad. Prueba con un modelo mas ligero "
                        "(llama3:latest, phi3:mini) o aumenta la RAM de Docker."
                    ) from exc2
                raise

    # ---- Heuristica de auto top-K ----
    _LIST_PATTERNS = (
        "lista todos", "listame todos", "lista los", "listame los",
        "enumerame", "enumera todos", "todos los empleados", "toda la plantilla",
        "todo el personal", "todo el equipo", "que empleados",
        "quienes son", "quienes trabajan", "quienes hay",
        "lista de empleados", "lista de personal", "dame el listado",
        "cada empleado", "cada trabajador", "cada persona", "cada uno de los",
        "una lista", "un listado", "listado de", "todos los trabajadores",
    )
    # Palabras que indican que la enumeracion es sobre PERSONAS (activa la
    # cobertura por persona: un fragmento de cada CV y contrato).
    _PERSON_WORDS = (
        "empleado", "plantilla", "personal", "trabajador", "persona", "equipo",
        "vendedor", "quienes", "quién", "quien", "sueldo", "salario", "correo",
        "cargo", "contrato", "cv",
    )

    @classmethod
    def _needs_high_top_k(cls, question: str) -> bool:
        q = cls._norm(question)
        return any(cls._norm(p) in q for p in cls._LIST_PATTERNS)

    @classmethod
    def _needs_person_coverage(cls, question: str) -> bool:
        q = cls._norm(question)
        return cls._needs_high_top_k(question) and any(cls._norm(w) in q for w in cls._PERSON_WORDS)

    # ---- Cache de ficheros de personas indexados ----
    _person_files_cache: list[str] | None = None

    @staticmethod
    def _norm(s: str) -> str:
        """Minusculas + sin tildes + slash unificado. Para comparar nombres."""
        import unicodedata
        s = unicodedata.normalize("NFD", s)
        s = "".join(c for c in s if unicodedata.category(c) != "Mn")
        return s.lower().replace("\\", "/")

    def _person_files(self) -> list[str]:
        """Lista cacheada de relative_path bajo Contratos o CVs_Empleados.

        Acepta tanto backslash (Windows) como slash. Devuelve los paths TAL
        COMO ESTAN guardados (sin normalizar) para que el `$in` de Chroma
        coincida exactamente con la metadata indexada.
        """
        if self._person_files_cache is None:
            try:
                metas = self._collection.get(include=["metadatas"])["metadatas"] or []
            except Exception:
                metas = []
            paths: set[str] = set()
            for m in metas:
                if not m:
                    continue
                rel = m.get("relative_path") or ""
                rel_norm = self._norm(rel)
                if rel_norm.startswith(("contratos/", "cvs_empleados/")):
                    paths.add(rel)  # se guarda con su separador original
            self._person_files_cache = sorted(paths)
            logger.info("Indexados %d ficheros de personas (Contratos + CVs)",
                         len(self._person_files_cache))
        return self._person_files_cache

    # Palabras a descartar como "nombres" porque son palabras comunes en
    # preguntas (no candidatas a coincidir con apellidos / nombres de fichero).
    _NAME_STOP = {
        # Interrogativas y verbos comunes
        "que", "quien", "quienes", "cuanto", "cuanta", "cuantos", "cuantas",
        "como", "donde", "cuando", "cual", "cuales", "por", "para", "con",
        "dame", "lista", "listame", "enumera", "enumerame", "sabes",
        "puedes", "dime", "explica", "resume", "muestra", "muestrame",
        "hola", "buenas", "segun", "sobre", "del", "los", "las", "una", "uno",
        # Conceptos de la propia pregunta
        "experiencia", "profesional", "personal", "contrato", "contratos",
        "empleado", "empleados", "salario", "salarios", "sueldo", "sueldos",
        "cargo", "cargos", "correo", "correos", "telefono", "empresa",
        "papel", "infinito", "departamento", "puesto", "formacion",
        "estudios", "educacion", "competencias", "certificaciones",
        # Filler
        "la", "el", "lo", "le", "se", "es", "su", "sus", "mi", "tu", "yo",
        "te", "me", "nos", "y", "o", "u", "ni", "a", "en", "de",
    }

    @classmethod
    def _proper_nouns(cls, question: str) -> set[str]:
        """Extrae palabras Capitalizadas (>=3 letras) que parezcan nombres propios."""
        import re
        candidates = set(re.findall(r"\b[A-ZÀ-Ý][a-zA-ZÀ-ſñÑ]{2,}\b", question))
        out: set[str] = set()
        for c in candidates:
            cn = cls._norm(c)
            if cn in cls._NAME_STOP:
                continue
            if cn.isdigit():
                continue
            out.add(c)
        return out

    def _files_matching_names(self, question: str) -> list[str]:
        """Devuelve los ficheros cuyo nombre contiene algun nombre de la pregunta."""
        names = self._proper_nouns(question)
        if not names:
            return []
        norm_names = {self._norm(n) for n in names if len(n) >= 3}
        if not norm_names:
            return []
        out: list[str] = []
        for f in self._person_files():
            # Quitar carpeta y extension; normalizar separadores y subrayados
            norm_path = self._norm(f).rsplit("/", 1)[-1].replace(".pdf", "")
            tokens = norm_path.replace("_", " ").split()
            if any(n in tokens for n in norm_names):
                out.append(f)
        return out

    def _all_chunks_of(self, rel_paths: list[str]) -> list[tuple[dict, str]]:
        """Devuelve [(metadata, texto), ...] de TODOS los chunks de los ficheros dados.

        Como `relative_path` puede haberse guardado con backslash en Windows,
        probamos AMBAS variantes (original y con slash) para no fallar.
        """
        if not rel_paths:
            return []
        # Generar variantes para cada path (original + con / + con \)
        variants: set[str] = set()
        for p in rel_paths:
            variants.add(p)
            variants.add(p.replace("\\", "/"))
            variants.add(p.replace("/", "\\"))
        try:
            data = self._collection.get(
                where={"relative_path": {"$in": sorted(variants)}},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.warning("No se pudieron forzar chunks por nombre: %s", exc)
            return []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        logger.info("Boost devolvio %d chunks para %d ficheros forzados",
                     len(docs), len(rel_paths))
        return list(zip(metas, docs))

    # Nota: anteriormente existia _full_plantilla_block que pre-construia un
    # listado completo de empleados a partir de los nombres de fichero y lo
    # inyectaba como contexto en preguntas tipo "lista todos". Se elimino por
    # tratarse de una respuesta pre-cocinada que escapaba del paradigma RAG.
    # La enumeracion explicita sigue disponible mediante el endpoint
    # /api/organigrama (un PDF generado, claramente etiquetado como tal y no
    # disfrazado de respuesta del LLM).

    def _per_person_chunks(self, search_text: str) -> list[tuple[dict, str]]:
        """Cobertura para enumeraciones: el fragmento MAS relevante de cada CV y contrato.

        El recuperador semantico devuelve los K fragmentos mas parecidos, sin
        garantizar uno por persona; en "lista todos los empleados con su correo"
        se quedaban fuera las cabeceras de muchos CVs. Aqui se busca solo entre
        los ficheros de personas y se toma el mejor fragmento de cada fichero.
        Son fragmentos reales del corpus (no texto sintetico) y la respuesta lo
        declara con la tecnica "cobertura_personas:N".
        """
        files = self._person_files()
        if not files:
            return []
        try:
            emb = Settings.embed_model.get_query_embedding(search_text)
            n = sum(1 for _ in self._collection.get(
                where={"relative_path": {"$in": files}}, include=[])["ids"])
            res = self._collection.query(
                query_embeddings=[emb], n_results=max(1, n),
                where={"relative_path": {"$in": files}},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.warning("No se pudo calcular la cobertura por persona: %s", exc)
            return []
        best: dict[str, tuple[dict, str]] = {}
        for meta, doc in zip(res["metadatas"][0], res["documents"][0]):
            rel = (meta or {}).get("relative_path")
            if rel and rel not in best:          # ya vienen ordenados por similitud
                best[rel] = (meta, doc)

        # En los CVs, la ficha de identidad (nombre, cargo, correo, telefono)
        # esta en la cabecera: el primer fragmento de la primera pagina. Para
        # enumerar personas usamos esa cabecera en lugar del fragmento "mas
        # parecido", que a menudo es otra seccion del CV.
        import json as _json
        def _pos(meta: dict) -> tuple[int, int]:
            try:
                page = int(meta.get("page_label") or 0)
            except (TypeError, ValueError):
                page = 0
            try:
                start = int(_json.loads(meta.get("_node_content", "{}")).get("start_char_idx") or 0)
            except (TypeError, ValueError):
                start = 0
            return page, start
        headers: dict[str, tuple[dict, str]] = {}
        cv_files = [f for f in files if self._norm(f).startswith("cvs_empleados/")]
        if cv_files:
            data = self._collection.get(where={"relative_path": {"$in": cv_files}},
                                        include=["documents", "metadatas"])
            for meta, doc in zip(data.get("metadatas") or [], data.get("documents") or []):
                rel = (meta or {}).get("relative_path")
                if rel and (rel not in headers or _pos(meta) < _pos(headers[rel][0])):
                    headers[rel] = (meta, doc)

        # Orden de menos a mas importante (el contexto se recorta por el principio):
        # primero el mejor fragmento de cada contrato y al final las fichas de los CVs.
        contracts = [v for k, v in best.items() if k not in headers]
        return contracts + [headers[k] for k in sorted(headers)]

    _SESSION_WORDS = ("subid", "subi ", "he subido", "adjunt", "nuevo", "nueva",
                      "actualizad", "ultimo", "ultima", "sesion", "generad")

    def _session_chunks(self, question: str) -> list[tuple[dict, str]]:
        """Fragmentos de los PDFs subidos en la sesion que tocan a la pregunta.

        Un PDF subido suele llamarse de forma generica ("CONTRATO DE
        TRABAJO.pdf"), asi que el refuerzo por nombre de fichero no lo
        encuentra, y en "sueldo de Dwight" el contrato original lo desplaza
        del top-k. Se anaden sus fragmentos si (a) contienen algun nombre
        propio de la pregunta o (b) la pregunta alude a algo subido o nuevo.
        """
        try:
            data = self._collection.get(where={"is_session_upload": True},
                                        include=["documents", "metadatas"])
        except Exception as exc:
            logger.warning("No se pudieron leer los PDFs de sesion: %s", exc)
            return []
        docs = data.get("documents") or []
        if not docs:
            return []
        q = self._norm(question)
        mentions_upload = any(w in q + " " for w in self._SESSION_WORDS)
        names = {self._norm(n) for n in self._proper_nouns(question)}
        out = []
        for meta, doc in zip(data.get("metadatas") or [], docs):
            text_norm = self._norm(doc or "")
            if mentions_upload or any(n in text_norm for n in names):
                out.append((meta or {}, doc))
        return out[:8]

    @staticmethod
    def _fit_budget(blocks: list[str]) -> tuple[list[str], int]:
        """Recorta el contexto para que quepa en la ventana del modelo.

        Ollama trunca en silencio si el prompt supera num_ctx. Estimamos
        ~3 caracteres por token (estimacion conservadora para espanol) y
        reservamos la respuesta y la plantilla del prompt. Los bloques estan
        ordenados de menos a mas relevante: se descartan por el principio.
        """
        budget_chars = (config.LLM_CONTEXT_WINDOW - config.LLM_NUM_PREDICT - 1800) * 3
        out = list(blocks)
        dropped = 0
        while out and sum(len(b) + 2 for b in out) > budget_chars:
            out.pop(0)
            dropped += 1
        return out, dropped

    @staticmethod
    def _unverified_citations(answer: str, ctx_blocks: list[str]) -> list[str]:
        """Ficheros .pdf citados en la respuesta que NO estan en el contexto enviado."""
        import re
        known = set()
        for b in ctx_blocks:
            m = re.match(r"\[([^\]]+)\]", b)
            if m:
                known.add(m.group(1).replace("\\", "/").rsplit("/", 1)[-1].lower())
        cited = {c for c in re.findall(r"[\w\-.áéíóúñÁÉÍÓÚÑ]+\.pdf", answer, flags=re.I)}
        return sorted(c for c in cited if c.lower() not in known)

    @staticmethod
    def _meta_source(meta: dict, text: str, via: str) -> Source:
        page = meta.get("page_label") or meta.get("page_number")
        try:
            page = int(page) if page is not None else None
        except (TypeError, ValueError):
            page = None
        snippet = text.strip().replace("\n", " ")
        if len(snippet) > 280:
            snippet = snippet[:277] + "..."
        return Source(file=meta.get("relative_path") or meta.get("file_name", "doc"),
                      page=page, score=None, snippet=snippet, via=via)

    # ---- Tecnicas auxiliares ----
    def _rewrite_query(self, question: str, llm: Ollama) -> str:
        prompt = REWRITE_PROMPT.format(query_str=question)
        try:
            resp = llm.complete(prompt)
            return str(resp).strip().strip("\"'")
        except Exception as exc:
            logger.warning("Query rewrite fallo: %s", exc)
            return question

    def _hyde_query(self, question: str, llm: Ollama) -> str:
        prompt = HYDE_PROMPT.format(query_str=question)
        try:
            resp = llm.complete(prompt)
            return str(resp).strip()
        except Exception as exc:
            logger.warning("HyDE fallo: %s", exc)
            return question

    # ---- API publica ----
    def query(
        self,
        question: str,
        model: str | None = None,
        top_k: int | None = None,
        use_hyde: bool = False,
        use_rewrite: bool = False,
        use_cache: bool = True,
    ) -> RAGResponse:
        question = (question or "").strip()
        chosen_model = (model or config.LLM_MODEL).strip()
        chosen_k = max(1, min(int(top_k) if top_k else config.TOP_K, 50))
        techs = []
        if use_rewrite:
            techs.append("query_rewrite")
        if use_hyde:
            techs.append("hyde")
        # Auto-amplia top_k cuando el usuario pide enumeraciones completas
        # (lista todos los empleados, toda la plantilla, etc.). Sin esto el
        # retriever entrega 10 chunks y se quedan muchos empleados fuera.
        if self._needs_high_top_k(question) and chosen_k < 30:
            logger.info("Auto top_k 30 (consulta tipo 'listar todos')")
            chosen_k = 30
            techs.append("auto_topk_30")

        if not question:
            return RAGResponse(
                answer="Por favor, formula una pregunta.",
                model=chosen_model, top_k=chosen_k,
            )

        # Clave de cache: solo las opciones que elige el usuario. Las tecnicas que
        # se anaden despues (force_files, cobertura...) no deben formar parte de
        # la clave, o la consulta guardada nunca volveria a encontrarse.
        cache_techs = tuple(techs)

        # Cache hit?
        if use_cache:
            hit = self._cache.get(question, chosen_model, chosen_k, cache_techs)
            if hit is not None:
                logger.info("Cache HIT")
                hit.cached = True
                return hit

        llm = self._get_llm(chosen_model)

        # 1. Reescritura opcional
        search_text = question
        rewritten = ""
        if use_rewrite:
            rewritten = self._rewrite_query(question, llm)
            search_text = rewritten or question
            logger.info("Query reescrita: %s", search_text)

        # 2. HyDE opcional (sustituye el texto de busqueda por un parrafo hipotetico)
        if use_hyde:
            hyde_text = self._hyde_query(question, llm)
            if hyde_text:
                search_text = hyde_text
                logger.info("HyDE generado (%d chars)", len(hyde_text))

        # 3. Recuperacion: si HyDE/rewrite ha cambiado el texto, usamos QueryBundle.
        retriever = self._index.as_retriever(similarity_top_k=chosen_k)
        if search_text != question:
            nodes = retriever.retrieve(QueryBundle(query_str=search_text))
        else:
            nodes = retriever.retrieve(question)

        # 4. Construir contexto.
        # IMPORTANTE: Ollama trunca el prompt POR EL PRINCIPIO si excede num_ctx.
        # Por eso ordenamos por relevancia ASCENDENTE: lo MENOS importante al
        # inicio (sera lo primero en perderse si hay truncamiento) y lo MAS
        # importante al final, junto a la pregunta. El orden final de
        # ctx_blocks (de cabeza a cola) es:
        #   [chunks recuperados, score asc] -> [cobertura por persona] -> [boost por nombre]
        # y _fit_budget descarta por la cabeza si no cabe en num_ctx.
        seen_keys: set[tuple[str, str]] = set()

        # 4a) Chunks recuperados semanticamente, ordenados ASC por score
        #     (LlamaIndex los devuelve DESC, asi que invertimos).
        retrieved_blocks: list[str] = []
        for sn in reversed(list(nodes)):
            meta = sn.node.metadata or {}
            tag = meta.get("relative_path") or meta.get("file_name", "doc")
            content = sn.node.get_content().strip()
            key = (tag, content[:120])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            retrieved_blocks.append(f"[{tag}]\n{content}")

        # 4b) BOOST POR NOMBRE PROPIO: chunks de ficheros que coinciden con
        #     un nombre propio de la pregunta. Son los MAS criticos: el usuario
        #     ha mencionado a esa persona explicitamente. Van al final del todo.
        # 4b-bis) COBERTURA POR PERSONA en enumeraciones ("lista todos los
        #     empleados con su correo"): el mejor fragmento de cada CV/contrato.
        extra_sources: list[Source] = []
        coverage_blocks: list[str] = []
        if self._needs_person_coverage(question):
            cov = self._per_person_chunks(search_text)
            for meta, text in cov:
                tag = meta.get("relative_path") or meta.get("file_name", "doc")
                key = (tag, text.strip()[:120])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                coverage_blocks.append(f"[{tag}]\n{text.strip()}")
                extra_sources.append(self._meta_source(meta, text, "cobertura"))
            if coverage_blocks:
                techs.append(f"cobertura_personas:{len(coverage_blocks)}")

        boost_blocks: list[str] = []
        boost_sources: list[Source] = []
        forced_files = self._files_matching_names(question)
        if forced_files:
            logger.info("Boost por nombre propio: forzando ficheros %s", forced_files)
            techs.append(f"force_files:{len(forced_files)}")
            for meta, text in self._all_chunks_of(forced_files):
                if not meta or not text:
                    continue
                tag = meta.get("relative_path") or meta.get("file_name", "doc")
                key = (tag, text.strip()[:120])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                boost_blocks.append(f"[{tag}]\n{text.strip()}")
                boost_sources.append(self._meta_source(meta, text, "nombre propio"))

        # 4c) PDFs SUBIDOS en la sesion que mencionan a la persona de la
        #     pregunta (o si la pregunta habla de algo subido/nuevo). Van al
        #     final: el usuario los ha subido precisamente para preguntar.
        session_blocks: list[str] = []
        session_sources: list[Source] = []
        for meta, text in self._session_chunks(question):
            tag = meta.get("relative_path") or meta.get("file_name", "doc")
            key = (tag, text.strip()[:120])
            if key in seen_keys:
                # ya recuperado por similitud: se mueve al final (mas peso)
                retrieved_blocks = [b for b in retrieved_blocks
                                    if not (b.startswith(f"[{tag}]\n") and
                                            b[len(tag) + 3:].startswith(text.strip()[:120]))]
            seen_keys.add(key)
            session_blocks.append(
                f"[{tag}]\n(PDF subido por el usuario en esta sesion; "
                f"no forma parte de la documentacion oficial)\n{text.strip()}")
            session_sources.append(self._meta_source(meta, text, "subido en la sesion"))
        if session_blocks:
            techs.append(f"pdf_sesion:{len(session_blocks)}")

        # Orden final: menos importante -> mas importante.
        # NOTA: anteriormente se inyectaba aqui un bloque [PLANTILLA_COMPLETA]
        # parseado desde los nombres de fichero. Se ha eliminado por considerarse
        # una respuesta pre-cocinada que escapaba del paradigma RAG (no era
        # informacion extraida semanticamente del corpus). La enumeracion
        # completa de empleados sigue disponible de forma EXPLICITA mediante el
        # endpoint /api/organigrama y el boton "Organigrama" de la interfaz.
        ctx_blocks = retrieved_blocks + coverage_blocks + boost_blocks + session_blocks
        ctx_blocks, dropped = self._fit_budget(ctx_blocks)
        if dropped:
            logger.warning("Contexto recortado: %d bloques menos relevantes fuera para no exceder num_ctx", dropped)
            techs.append(f"contexto_recortado:{dropped}")
        context_str = "\n\n".join(ctx_blocks)

        full_prompt = QA_PROMPT_TEMPLATE.format(
            context_str=context_str, query_str=question
        )
        try:
            answer = self._complete_with_retry(
                llm, full_prompt,
                full_context_blocks=ctx_blocks,
                original_question=question,
            )
        except Exception as exc:
            logger.error("LLM fallo: %s", exc)
            answer = str(exc)

        # Las citas deben corresponder a documentos realmente enviados al LLM.
        bad = self._unverified_citations(answer, ctx_blocks)
        if bad:
            logger.warning("Citas no verificadas en la respuesta: %s", bad)
            techs.append("cita_no_verificada")
            answer += ("\n\nAviso: la respuesta cita " + ", ".join(bad) +
                       ", que no esta entre los documentos consultados. "
                       "Comprueba el dato en las fuentes listadas.")

        # Fuentes: primero los ficheros pedidos por nombre, luego la busqueda
        # semantica y por ultimo la cobertura por persona (sin duplicados).
        # Solo se listan fragmentos que de verdad llegaron al modelo.
        sent = " ".join(context_str.split())
        sources: list[Source] = []
        seen_src: set[tuple[str, int | None, str]] = set()
        for s in session_sources + boost_sources + self._nodes_to_sources(nodes) + extra_sources:
            k = (s.file, s.page, s.snippet[:80])
            probe = " ".join(s.snippet.split())[:60]
            if probe and probe not in sent:
                continue
            if k not in seen_src:
                seen_src.add(k)
                sources.append(s)
        resp = RAGResponse(
            answer=answer, sources=sources,
            model=chosen_model, top_k=chosen_k,
            techniques=techs, rewritten_query=rewritten,
            cached=False,
        )
        if use_cache:
            self._cache.put(question, chosen_model, chosen_k, cache_techs, resp)
        return resp

    def summarize_document(
        self, relative_path: str, model: str | None = None
    ) -> dict[str, Any]:
        """Resume un documento concreto recuperando todos sus chunks."""
        chosen_model = (model or config.LLM_MODEL).strip()
        llm = self._get_llm(chosen_model)

        # Buscar todos los chunks de ese fichero
        # La ruta puede llegar con "/" y estar guardada con "\\" (Windows) o al reves.
        variants = sorted({relative_path, relative_path.replace("\\", "/"),
                           relative_path.replace("/", "\\")})
        data = self._collection.get(
            include=["documents", "metadatas"],
            where={"relative_path": {"$in": variants}},
        )
        docs = data.get("documents") or []
        if not docs:
            return {"file": relative_path, "summary": "No hay chunks para ese documento.", "chunks": 0}

        full_text = "\n\n".join(docs)
        if len(full_text) > 20000:
            full_text = full_text[:20000] + "... [truncado]"

        prompt = SUMMARY_PROMPT.format(context_str=full_text)
        try:
            summary = str(llm.complete(prompt)).strip()
        except Exception as exc:
            summary = f"Error generando resumen: {exc}"

        return {
            "file": relative_path,
            "summary": summary,
            "chunks": len(docs),
            "model": chosen_model,
        }

    def list_indexed_documents(self) -> dict[str, Any]:
        all_metas = self._collection.get(include=["metadatas"])["metadatas"]
        files: Counter[str] = Counter()
        cats: Counter[str] = Counter()
        session_files: set[str] = set()
        for meta in all_metas:
            if not meta:
                continue
            rel = meta.get("relative_path") or meta.get("file_name") or "desconocido"
            files[rel] += 1
            cats[meta.get("categoria", "raiz")] += 1
            if meta.get("is_session_upload"):
                session_files.add(rel)
        return {
            "total_chunks": sum(files.values()),
            "total_files": len(files),
            "categorias": dict(cats),
            "files": [
                {"file": f, "chunks": n, "session": f in session_files}
                for f, n in sorted(files.items())
            ],
        }

    # ---- Uploads de PDF en memoria de sesion ----
    def _extract_pdf_pages(self, pdf_path: Path) -> list[tuple[int, str]]:
        """Devuelve [(pagina, texto)] usando PyMuPDF (rapido y sin dependencias extra)."""
        import pymupdf  # type: ignore
        out: list[tuple[int, str]] = []
        doc = pymupdf.open(str(pdf_path))
        try:
            for i, page in enumerate(doc):
                txt = page.get_text("text") or ""
                if txt.strip():
                    out.append((i + 1, txt))
        finally:
            doc.close()
        return out

    def add_session_pdf(self, pdf_path: Path, original_name: str) -> dict[str, Any]:
        """Indexa un PDF subido por el usuario marcandolo como temporal de sesion.

        Estos chunks llevan metadata `is_session_upload=True` y se borran al
        arrancar el servidor.
        """
        pages = self._extract_pdf_pages(pdf_path)
        if not pages:
            return {"file": original_name, "pages": 0, "chunks": 0,
                    "error": "No se pudo extraer texto del PDF (es escaneado?)"}

        rel_path = f"_session/{original_name}"
        docs: list[Document] = []
        for page_num, text in pages:
            docs.append(Document(
                text=text,
                metadata={
                    "relative_path": rel_path,
                    "file_name": original_name,
                    "file_path": str(pdf_path),
                    "page_label": page_num,
                    "page_number": page_num,
                    "categoria": "_session",
                    "is_session_upload": True,
                },
            ))

        from .ingest import prepare_for_embedding
        for d in docs:
            prepare_for_embedding(d)   # misma vectorizacion que el corpus
        splitter = SentenceSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
        )
        nodes = splitter.get_nodes_from_documents(docs)
        # Asegurarnos de propagar la metadata clave a cada nodo (LlamaIndex
        # la propaga ya, pero la fijamos por seguridad).
        for n in nodes:
            n.metadata.update({
                "relative_path": rel_path,
                "file_name": original_name,
                "categoria": "_session",
                "is_session_upload": True,
            })
        self._index.insert_nodes(nodes)
        # La cache de respuestas pierde validez al cambiar el corpus
        self._cache.clear()
        return {
            "file": original_name,
            "rel_path": rel_path,
            "pages": len(pages),
            "chunks": len(nodes),
        }

    def list_session_uploads(self) -> list[dict[str, Any]]:
        """Devuelve la lista de PDFs subidos durante la sesion actual."""
        try:
            result = self._collection.get(
                where={"is_session_upload": True},
                include=["metadatas"],
            )
        except Exception as exc:
            logger.warning("No se pudieron listar uploads de sesion: %s", exc)
            return []
        metas = result.get("metadatas") or []
        files: Counter[str] = Counter()
        for m in metas:
            if not m:
                continue
            rel = m.get("relative_path") or m.get("file_name") or "desconocido"
            files[rel] += 1
        return [{"file": f, "chunks": n} for f, n in sorted(files.items())]

    def clear_session_uploads(self) -> int:
        """Borra todos los chunks marcados como `is_session_upload=True`."""
        try:
            result = self._collection.get(
                where={"is_session_upload": True},
                include=[],
            )
        except Exception as exc:
            logger.warning("No se pudieron limpiar uploads de sesion: %s", exc)
            return 0
        ids = result.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
            # Limpiar cache de personas porque la coleccion ha cambiado
            self._person_files_cache = None
            self._cache.clear()
            logger.info("Borrados %d chunks de uploads de sesion", len(ids))
        return len(ids)

    def cache_clear(self) -> dict[str, Any]:
        self._cache.clear()
        return self._cache.stats()

    def cache_stats(self) -> dict[str, Any]:
        return self._cache.stats()

    # ---- Utilidades ----
    @staticmethod
    def _nodes_to_sources(nodes) -> list[Source]:
        out: list[Source] = []
        for sn in nodes:
            node = sn.node
            metadata = node.metadata or {}
            file_id = (
                metadata.get("relative_path")
                or metadata.get("file_name")
                or metadata.get("file_path")
                or "desconocido"
            )
            page = metadata.get("page_label") or metadata.get("page_number")
            try:
                page_int = int(page) if page is not None else None
            except (TypeError, ValueError):
                page_int = None
            snippet = node.get_content().strip().replace("\n", " ")
            if len(snippet) > 280:
                snippet = snippet[:277] + "..."
            out.append(Source(file=file_id, page=page_int, score=sn.score, snippet=snippet))
        return out


_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine
