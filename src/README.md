# `src/`: código del sistema

| Módulo | Qué hace |
|---|---|
| `config.py` | Configuración centralizada: rutas, modelos, *top-K*, tamaño de fragmento, puertos. Todo se puede cambiar por variables de entorno o `.env`. |
| `ingest.py` | **Ingesta.** PDF → texto (PyMuPDF) → fragmentos de 512 tokens con 64 de solapamiento → *embeddings* (`nomic-embed-text`) → ChromaDB. Modos `--reset`, `--sync` (solo lo nuevo o modificado) y `--status`. |
| `rag.py` | **Motor de consulta.** Recuperación semántica, *Query Rewriting* y *HyDE* opcionales, cobertura por persona en preguntas de enumeración, control del tamaño del contexto, prompt con reglas de citación, aviso de citas no verificadas, caché LRU, resumen de documentos y PDF de sesión. |
| `server.py` | **API FastAPI.** Chat, modelos, documentos, visor PDF, resumen, subida de PDF, organigrama, generación de PDF y caché. También sirve el chat web. |
| `cli.py` | Cliente de terminal: `python -m src.cli "pregunta"`, `--model` y `--list-models`. |
| `organigrama.py` | Genera el organigrama en PDF a partir de los CV y contratos, sin depender del LLM. |
| `pdfgen.py` | Redacta un documento con el LLM usando el contexto recuperado y lo maqueta en PDF con ReportLab. |

## Flujo de una pregunta (`RAGEngine.query`)

1. Se mira la caché, si está activada.
2. Opcionalmente se reescribe la pregunta (*Rewriting*) o se genera una respuesta hipotética para buscar con ella (*HyDE*).
3. Se recuperan los *top-K* fragmentos más parecidos de ChromaDB. Si la pregunta pide «todos», el *top-K* sube a 30.
4. Si la pregunta nombra a personas o pide una lista de empleados, se añaden los fragmentos de sus documentos.
5. Se construye el prompt dentro del presupuesto de contexto del modelo y se llama al LLM. Si se queda sin memoria, se reintenta con la mitad más relevante.
6. Se devuelven la respuesta, las fuentes y los avisos (por ejemplo, citas que no estaban en el contexto).
