import hashlib
import os
import zipfile
import zlib

import numpy as np
from sentence_transformers import SentenceTransformer
from database import SessionLocal, ScriptModel

MODEL_NAME = 'all-MiniLM-L6-v2'
# Precomputed embeddings for every script line. Encoding them all takes minutes
# on a CPU, so the file is committed. It is rebuilt automatically whenever the
# script lines or MODEL_NAME change; commit the new file when that happens.
EMBEDDINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "script_embeddings.npz")


def _fingerprint(texts):
    digest = hashlib.sha256(MODEL_NAME.encode("utf-8"))
    for text in texts:
        data = text.encode("utf-8")
        digest.update(len(data).to_bytes(4, "big"))
        digest.update(data)
    return digest.hexdigest()


def _normalize(vectors):
    """Scale rows to unit length, so a dot product is the cosine similarity."""
    vectors = vectors.astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors


def _to_int8(vectors):
    """Shrink to a quarter of the size. The per-row scale cancels out in _normalize."""
    peak = np.maximum(np.abs(vectors).max(axis=1, keepdims=True), 1e-12)
    return np.round(vectors / peak * 127).astype(np.int8)

class ScriptVectorSearch:
    def __init__(self):
        self.model = None
        self.scripts_cache = []
        self.embeddings_cache = None
        self.load_and_initialize()

    def load_and_initialize(self):
        if self.embeddings_cache is not None:
            return

        print(f"Initializing Hugging Face embedding model ({MODEL_NAME})...")
        self.model = SentenceTransformer(MODEL_NAME)

        session = SessionLocal()
        # Row order must be stable: embeddings are matched to lines by position
        results = session.query(ScriptModel).order_by(ScriptModel.id).all()
        session.close()

        if not results:
            print("Warning: No scripts found in database for vector indexing.")
            return

        self.scripts_cache = [{
            'id': r.id,
            'season': r.season,
            'episode': r.episode,
            'speaker': r.speaker,
            'line_text': r.line_text,
            'viewers': r.us_viewers_millions
        } for r in results]

        texts = [s['line_text'] for s in self.scripts_cache]
        fingerprint = _fingerprint(texts)
        vectors = self._load_embeddings(fingerprint)
        if vectors is None:
            print(f"Generating vector embeddings for {len(texts)} script lines (this can take several minutes)...")
            vectors = _to_int8(self.model.encode(texts, show_progress_bar=False))
            self._save_embeddings(vectors, fingerprint)
        self.embeddings_cache = _normalize(vectors)
        print(f"Vector search index ready with {len(texts)} script lines!")

    def _load_embeddings(self, fingerprint):
        """Return the stored embeddings, or None if they are missing or out of date."""
        try:
            with np.load(EMBEDDINGS_FILE) as stored:
                if str(stored["fingerprint"]) == fingerprint:
                    return stored["embeddings"]
            print("Stored embeddings do not match the script lines.")
        except FileNotFoundError:
            print("No stored embeddings found.")
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as e:
            print(f"Could not read stored embeddings: {e}")
        return None

    def _save_embeddings(self, vectors, fingerprint):
        # Write to a temporary file first so an interrupted save leaves no partial index
        temp_file = f"{EMBEDDINGS_FILE}.{os.getpid()}.tmp"
        try:
            with open(temp_file, "wb") as f:
                np.savez_compressed(f, embeddings=vectors, fingerprint=fingerprint)
            os.replace(temp_file, EMBEDDINGS_FILE)
        except OSError as e:
            print(f"Could not save embeddings, they will be rebuilt on the next start: {e}")

    def search(self, query: str, top_k: int = 4):
        if self.embeddings_cache is None or len(self.scripts_cache) == 0:
            print("Search index is empty.")
            return []

        query_vector = _normalize(self.model.encode([query]))[0]
        similarities = self.embeddings_cache @ query_vector
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx]) * 100
            item = self.scripts_cache[idx]
            results.append({
                "episode": f"S{item['season']}E{item['episode']}",
                "character": item['speaker'],
                "line": item['line_text'],
                "viewers_millions": item['viewers'],
                "score": round(score, 1)
            })
        return results

search_engine = ScriptVectorSearch()