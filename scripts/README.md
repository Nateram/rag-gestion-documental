# `scripts/`

## `launch_all.py`: arranque en un comando

```bash
python scripts/launch_all.py                    # detecta el mejor modo
python scripts/launch_all.py --mode docker-gpu  # Ollama en Docker con GPU NVIDIA
python scripts/launch_all.py --mode docker-cpu  # Ollama en Docker sin GPU
python scripts/launch_all.py --mode native      # Ollama instalado en el equipo
python scripts/launch_all.py --model llama3:latest --reindex
```

1. Para contenedores y servidores anteriores del proyecto.
2. Elige dónde corre Ollama (Docker + GPU, Docker CPU o nativo).
3. Descarga `nomic-embed-text` si falta y te deja elegir el LLM.
4. Comprueba el índice: si faltan PDF, si hay alguno modificado o si el índice es antiguo, lo sincroniza.
5. Arranca el servidor en <http://localhost:8000>.

## `run_tests.py`: banco de pruebas

Con el servidor arrancado:

```bash
python scripts/run_tests.py
python scripts/run_tests.py --model llama3:latest --top-k 15
python scripts/run_tests.py --only 1,3,5 --skip-pdf --skip-summarize
```

Lanza preguntas contra `/api/chat` y comprueba palabras clave, entidades obligatorias y fuentes esperadas. Incluye un **caso negativo**: una pregunta sin respuesta en los documentos, en la que el sistema debe reconocer que no lo sabe. También prueba `/api/summarize` y `/api/generate-pdf`.
