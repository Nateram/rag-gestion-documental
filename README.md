# Sistema RAG de Gestión de Información Empresarial

Asistente que responde preguntas en lenguaje natural sobre la documentación interna de una empresa (CV, contratos, políticas, proyectos, informes…) y **cita el documento del que saca cada dato**. Todo funciona **en local**: ni los documentos ni las preguntas salen del equipo.

> Trabajo Fin de Máster · Máster Universitario en Inteligencia Artificial · UNIR (2026)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-7B3FE4)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6B35)
![Ollama](https://img.shields.io/badge/Ollama-LLM%20local-000000)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

---

## ¿Qué problema resuelve?

En una empresa la información está repartida en decenas de PDF. Encontrar un dato concreto («¿cuál es el sueldo de X?», «¿qué proyectos hay para 2026?») obliga a abrir documentos uno a uno. Un chatbot genérico no sirve, porque no conoce esos documentos, se inventa respuestas y obligaría a enviar datos privados a un servicio externo.

Este sistema usa **RAG (Retrieval-Augmented Generation)**:

1. **Busca** los fragmentos de los documentos que tratan de la pregunta.
2. **Se los da al modelo de lenguaje** junto con la pregunta.
3. **Responde solo con esa información** e indica la fuente. Si el dato no está en los documentos, lo dice en vez de inventarlo.

## Características

| | |
|---|---|
| 🔒 **100 % local** | LLM y *embeddings* servidos por Ollama; ChromaDB como base vectorial. Sin APIs externas. |
| 📎 **Respuestas verificables** | Cada respuesta lista sus fuentes. Un clic abre el PDF original en un visor integrado. Además, el sistema avisa si el modelo cita un documento que no estaba en el contexto. |
| 🔁 **Modelo intercambiable** | Selector en la web con todos los modelos instalados en Ollama (Llama 3, Llama 3.1, Mistral…). |
| 🧠 **Técnicas avanzadas opcionales** | *Query Rewriting*, *HyDE* y caché LRU de respuestas, cada una con su casilla en la web. |
| 👥 **Consultas de cobertura** | Preguntas tipo «lista todos los empleados con su correo» garantizan un fragmento de cada persona, en vez de depender solo del *top-K*. |
| 📄 **Más que preguntas** | Resumen de documentos, organigrama generado automáticamente, generación de PDF a partir de los documentos y subida de PDF propios durante la sesión. |
| 🚀 **Arranque en un comando** | Un lanzador detecta Docker + GPU NVIDIA, Docker CPU o Ollama nativo, descarga los modelos y crea o actualiza el índice. |
| ✅ **Banco de pruebas** | Batería automática contra la API: palabras clave, fuentes esperadas y un caso negativo para medir alucinaciones. |

## Arquitectura

```mermaid
flowchart LR
    subgraph Ingesta["Ingesta (offline)"]
        A[PDF de la empresa] --> B[Extracción de texto<br/>PyMuPDF]
        B --> C[Fragmentos de 512 tokens<br/>solapamiento 64]
        C --> D[Embeddings<br/>nomic-embed-text]
        D --> E[(ChromaDB)]
    end
    subgraph Consulta["Consulta (online)"]
        Q[Pregunta] --> R[Rewriting / HyDE<br/>opcionales]
        R --> S[Búsqueda semántica<br/>top-K]
        E --> S
        S --> T[Prompt con contexto<br/>y reglas de citación]
        T --> U[LLM local<br/>Llama 3 en Ollama]
        U --> V[Respuesta + fuentes]
    end
    W[Chat web] <--> X[API FastAPI] <--> Q
```

| Capa | Tecnología |
|---|---|
| Orquestación RAG | LlamaIndex |
| Base vectorial | ChromaDB (local o en Docker) |
| LLM y *embeddings* | Ollama: `llama3` (por defecto) y `nomic-embed-text` (768 dimensiones) |
| API | FastAPI + Uvicorn |
| Interfaz | HTML, CSS y JavaScript sin *frameworks* |
| Despliegue | Docker Compose, con *override* opcional para GPU NVIDIA |

## Resultados

Evaluación realizada para el TFM con un corpus de **57 PDF** de una empresa ficticia:

- **8 de 8** consultas del banco de pruebas respondidas correctamente.
- Con GPU (RTX 5070 Ti, 16 GB):

| | CPU | GPU | Mejora |
|---|---|---|---|
| Generación de *embeddings* | 1,8 ítems/s | 55 ítems/s | ×30 |
| Indexación completa del corpus | 135 s | 22 s | ÷6 |
| Latencia media por consulta | 9 s | 2,5 s | ÷3,6 |

## Puesta en marcha

### Requisitos

- Python 3.10 o superior
- [Ollama](https://ollama.com/download), o Docker (con NVIDIA Container Toolkit si quieres usar la GPU)
- 16 GB de RAM recomendados. La GPU es opcional.

### Opción rápida: el lanzador

```bash
git clone https://github.com/Nateram/rag-gestion-documental.git
cd rag-gestion-documental
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/launch_all.py
```

El lanzador elige el modo de ejecución, descarga `nomic-embed-text`, te deja elegir el LLM, indexa `data/pdfs/` si hace falta y abre el servidor en <http://localhost:8000>.

Opciones útiles: `--mode docker-gpu | docker-cpu | native`, `--model llama3:latest` y `--reindex`.

### Opción manual

```bash
ollama pull nomic-embed-text
ollama pull llama3

python -m src.ingest            # indexa data/pdfs/ en ChromaDB
python -m src.server            # http://localhost:8000
```

Otros comandos:

```bash
python -m src.ingest --status   # ¿faltan PDF por indexar o el índice está desactualizado?
python -m src.ingest --sync     # indexa solo lo nuevo o modificado
python -m src.cli "¿Qué proyectos hay previstos para 2026?"   # consulta desde la terminal
python scripts/run_tests.py     # banco de pruebas (con el servidor arrancado)
```

Toda la configuración (modelo, *top-K*, tamaño de fragmento, rutas, puertos) se puede cambiar con variables de entorno. Consulta [`.env.example`](.env.example).

## Ejemplos de preguntas

- ¿Cuál es el correo y el sueldo anual de Dwight Schrute?
- Lista todos los empleados con su puesto.
- ¿Qué proyectos tiene previstos la empresa para 2026?
- Resume la política de procedimientos.
- ¿Qué riesgos identifica el análisis de riesgos?

## API

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/chat` | Pregunta. Parámetros: `model`, `top_k`, `use_rewrite`, `use_hyde`, `use_cache` |
| `GET` | `/api/models` | Modelos disponibles en Ollama |
| `GET` | `/api/documents` | Documentos indexados, por categoría |
| `GET` | `/api/pdf/{ruta}` | Sirve un PDF del corpus (visor de fuentes) |
| `POST` | `/api/summarize` | Resume un documento |
| `POST` | `/api/upload` | Sube un PDF a la sesión actual |
| `GET` | `/api/organigrama` | Genera el organigrama en PDF |
| `POST` | `/api/generate-pdf` | Genera un PDF a partir de los documentos |
| `GET`, `POST` | `/api/cache/stats`, `/api/cache/clear` | Estado y vaciado de la caché |
| `GET` | `/api/health` | Estado del motor |

La documentación interactiva está en <http://localhost:8000/docs>.

## Estructura del repositorio

```
├── src/                 # Código del sistema (ver src/README.md)
├── scripts/             # Lanzador y banco de pruebas (ver scripts/README.md)
├── web/index.html       # Chat web
├── data/pdfs/           # Corpus de la empresa ficticia (ver data/README.md)
├── docker-compose.yml       # Ollama + ChromaDB
├── docker-compose.gpu.yml   # Override para usar la GPU NVIDIA
├── requirements.txt
└── .env.example
```

## Metodología

El proyecto se desarrolló con **Scrum adaptado** a una sola persona, en cinco *sprints* de dos semanas: RAG mínimo → API y chat web → visor PDF y citas → técnicas avanzadas → despliegue y pruebas. El historial de ramas de este repositorio sigue esa misma organización (`feature/*` → `develop` → `main`, con una versión etiquetada por hito). Consulta el [CHANGELOG](CHANGELOG.md).

## Autor

**Pablo Natera Muñoz**, ingeniero de software.
Trabajo dirigido por José Ángel de Bustos Pérez.
