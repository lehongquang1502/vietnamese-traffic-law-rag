import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

# Paths
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
DEFAULT_PDF_PATH = DATA_DIR / "nghidinh100_giaothong.pdf"

# API Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Model Configuration
LLM_MODEL_NAME = "gemini-3.5-flash"
EMBEDDING_MODEL_NAME = "models/gemini-embedding-001"

# RAG Hyperparameters
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
TOP_K_RETRIEVAL = 3

