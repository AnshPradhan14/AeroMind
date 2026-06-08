import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MANUAL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'docs', 'maintenance_manual.txt')

class SimpleRAG:
    def __init__(self, manual_path=MANUAL_PATH):
        self.sections = []
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = None
        self._load_and_index(manual_path)

    def _load_and_index(self, manual_path):
        if not os.path.exists(manual_path):
            print(f"Manual not found at {manual_path}")
            return

        with open(manual_path, 'r') as f:
            content = f.read()

        # Split by "SECTION"
        raw_sections = re.split(r'SECTION \d+:', content)
        # Drop the header (first element)
        for s in raw_sections[1:]:
            cleaned = s.strip()
            if cleaned:
                self.sections.append(cleaned)
        
        if self.sections:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.sections)

    def search(self, query: str, top_k: int = 1) -> str:
        if not self.sections or self.tfidf_matrix is None:
            return "No maintenance manual available."
            
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get top k indices
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.05:  # threshold
                results.append(self.sections[idx])
                
        if not results:
            return "No relevant manual sections found."
            
        return "\n\n---\n\n".join(results)

# Global singleton
rag_system = SimpleRAG()

def get_manual_context(query: str) -> str:
    return rag_system.search(query)
