# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y [versionado semántico](https://semver.org/lang/es/).

## [1.2.0] - 2026-12-16
### Añadido
- Documentación: README principal, README de cada carpeta y este changelog.

### Corregido
- La ingesta solo indexaba cuando la colección estaba vacía, así que los 12 contratos nunca llegaban al índice. Nuevos modos `--sync` y `--status`, y el lanzador sincroniza al arrancar.
- `--reset` borraba la carpeta con el cliente de Chroma abierto y se perdía lo indexado después.
- Los *embeddings* incluían la ruta, la página y la categoría, y ese ruido empeoraba la búsqueda (*top-10*: 7/10 → 10/10). Ahora solo se vectorizan el nombre del fichero y el texto, y los índices antiguos se reconstruyen solos.
- Las preguntas de enumeración («correo de todos los empleados») perdían personas: ahora se garantiza un fragmento de cada una.
- Se avisa cuando la respuesta cita un documento que no estaba en el contexto.
- Errata en el dominio de correo de dos PDF del corpus. `--sync` también detecta PDF modificados.
- Los PDF generados salían con marcas `**` de Markdown; ahora el formato es limpio. Los PDF subidos en la sesión se tienen en cuenta al generar.

## [1.1.0] - 2026-07-03
### Añadido
- Modo GPU para Ollama (`docker-compose.gpu.yml`), detectado por el lanzador.
- Subida de PDF durante la sesión.
- Organigrama generado automáticamente en PDF.
- Generación de documentos PDF a partir del contexto recuperado.

## [1.0.0] - 2026-05-09
### Añadido
- Docker Compose para Ollama y ChromaDB.
- Lanzador `scripts/launch_all.py` con los modos Docker GPU, Docker CPU y nativo.
- Banco de pruebas automatizado `scripts/run_tests.py`.

## [0.3.0] - 2026-04-25
### Añadido
- Resumen de documentos y caché LRU expuestos en la API.

## [0.2.0] - 2026-04-11
### Añadido
- API REST con FastAPI y chat web.
- Visor de los PDF originales para comprobar las fuentes.

## [0.1.0] - 2026-03-14
### Añadido
- RAG mínimo viable: ingesta de PDF en ChromaDB, motor de consulta con Ollama y cliente de terminal.
- Corpus de la empresa ficticia.
