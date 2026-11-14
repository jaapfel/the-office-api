import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from database import SessionLocal, ScriptModel

class ScriptVectorSearch:
    def __init__(self):
        self.model = None
        self.scripts_cache = []
        self.embeddings_cache = None
        self.load_and_initialize()

    def load_and_initialize(self):
        if self.embeddings_cache is not None:
            return

        print("Initializing Hugging Face embedding model (all-MiniLM-L6-v2)...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

        session = SessionLocal()
        # Load up to 6,000 script lines for fast local vector search
        results = session.query(ScriptModel).limit(6000).all()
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
        print(f"Generating vector embeddings for {len(texts)} script lines...")
        self.embeddings_cache = self.model.encode(texts, show_progress_bar=False)
        print("Vector search index successfully built and ready!")

    def search(self, query: str, top_k: int = 4):
        if self.embeddings_cache is None or len(self.scripts_cache) == 0:
            print("Search index is empty.")
            return []

        query_vector = self.model.encode([query])
        similarities = cosine_similarity(query_vector, self.embeddings_cache)[0]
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