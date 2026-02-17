# Script para instalar todas las dependencias necesarias

# Lista de dependencias
requirements = [
    "llama-index>=0.11.0",
    "llama-index-vector-stores-chroma>=0.3.0",
    "llama-index-embeddings-huggingface>=0.3.0",
    "llama-index-llms-ollama>=0.3.0",
    "llama-index-readers-file>=0.2.0",
    "chromadb>=0.5.0",
    "sentence-transformers>=3.0.0",
    "transformers>=4.40.0",
    "torch>=2.1.0",
    "pymupdf>=1.24.0",
    "fastapi>=0.110.0",
    "uvicorn[standard]>=0.27.0",
    "pydantic>=2.5.0",
    "ollama>=0.3.0",
    "httpx>=0.27.0",
    "python-dotenv>=1.0.0",
    "tqdm>=4.66.0",
]

# Instalación de dependencias
import subprocess
import sys

def install_packages():
    for package in requirements:
        try:
            print(f"Instalando {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        except subprocess.CalledProcessError as e:
            print(f"Error al instalar {package}: {e}")

if __name__ == "__main__":
    install_packages()