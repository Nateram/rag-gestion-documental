"""Cliente de línea de comandos para probar el RAG sin la UI.

Útil para probar rápidamente que la ingesta + LLM funcionan
antes de lanzar el servidor web.

Uso:
    python -m src.cli                                  # modo interactivo
    python -m src.cli "¿quién es el CEO?"              # una sola pregunta
    python -m src.cli --model llama3:latest "..."      # elegir modelo
    python -m src.cli --list-models                    # listar modelos disponibles
"""
from __future__ import annotations

import argparse

from .rag import get_engine, list_ollama_models


def _print_response(response) -> None:
    print()
    print(f"Respuesta (modelo: {response.model}):")
    print("-" * 60)
    print(response.answer)
    print()
    if response.sources:
        print("Fuentes:")
        for i, src in enumerate(response.sources, start=1):
            page = f" (p. {src.page})" if src.page is not None else ""
            score = f" score={src.score:.3f}" if src.score is not None else ""
            print(f"  [{i}] {src.file}{page}{score}")
            if src.snippet:
                print(f"      \"{src.snippet}\"")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cliente CLI para el RAG empresarial")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Modelo Ollama a utilizar (por defecto, el configurado en config.py)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Solo listar los modelos disponibles en Ollama y salir",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Pregunta (si se omite, entra en modo interactivo)",
    )
    args = parser.parse_args()

    if args.list_models:
        print("Modelos disponibles en Ollama:")
        for m in list_ollama_models():
            print(f"  - {m}")
        return

    engine = get_engine()

    # Modo uno-shot
    if args.question:
        question = " ".join(args.question)
        response = engine.query(question, model=args.model)
        _print_response(response)
        return

    # Modo interactivo
    print("RAG empresarial - escribe una pregunta (Ctrl+C para salir)")
    if args.model:
        print(f"Modelo: {args.model}")
    print("-" * 60)
    try:
        while True:
            question = input("> ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit", "salir"}:
                break
            response = engine.query(question, model=args.model)
            _print_response(response)
    except (KeyboardInterrupt, EOFError):
        print("\nAdios!")


if __name__ == "__main__":
    main()
