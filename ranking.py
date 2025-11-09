import math
import json
import os
from typing import List, Dict, Any
from collections import Counter # <-- This is needed for TfIdfRanker
from ir_core.io_utils import load_pickle

# --- Your Official BM25 Ranker ---

class BM25Ranker:
    """
    Your official BM25 ranking model.
    """
    def __init__(self, index_dir: str, k1: float = 1.2, b: float = 0.75):
        """
        Loads all the necessary index files and stats.
        """
        print(f"Loading BM25 Ranker from directory: {index_dir}")
        
        # 1. Load the main index
        index_path = os.path.join(index_dir, "inverted_index.pkl")
        self.index: Dict[str, Dict[int, Dict[str, Any]]] = load_pickle(index_path)
        
        # 2. Load term statistics
        term_stats_path = os.path.join(index_dir, "term_stats.json")
        with open(term_stats_path, "r", encoding="utf-8") as f:
            term_stats = json.load(f)
        self.idf: Dict[str, float] = term_stats["idf"]

        # 3. Load document statistics
        doc_stats_path = os.path.join(index_dir, "doc_stats.json")
        with open(doc_stats_path, "r", encoding="utf-8") as f:
            doc_stats = json.load(f)

        self.doc_len: Dict[int, int] = {int(k): v for k, v in doc_stats["doc_len"].items()}
        self.N: int = doc_stats["N"]
        self.avgdl: float = doc_stats["avgdl"]
        
        # 4. Store BM25 parameters
        self.k1 = k1
        self.b = b
        
        print("BM25 Ranker loaded successfully.")

    def rank(self, query_terms: List[str]) -> Dict[int, float]:
        """
        Takes a list of preprocessed query terms and returns a dict 
        of {doc_id: score}
        """
        scores: Dict[int, float] = {}
        
        for t in query_terms:
            postings = self.index.get(t)
            if not postings:
                continue
            
            idf = self.idf.get(t, 0.0)
            if idf == 0.0:
                continue
                
            for doc_id, payload in postings.items():
                tf = payload["tf"]
                dl = self.doc_len.get(doc_id, 0)
                
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / (self.avgdl + 1e-9)))
                increment = idf * (tf * (self.k1 + 1)) / (denom + 1e-9)
                
                scores[doc_id] = scores.get(doc_id, 0.0) + increment
                
        return scores

# --- Your Official TF-IDF Ranker ---

class TfIdfRanker:
    """
    Your official TF-IDF (with Cosine Similarity) ranking model.
    Uses log-frequency weighting.
    """
    def __init__(self, index_dir: str):
        """
        Loads all the necessary index files and pre-computes
        document vector norms.
        """
        print(f"Loading TfIdfRanker from directory: {index_dir}")
        
        # 1. Load the main index
        index_path = os.path.join(index_dir, "inverted_index.pkl")
        self.index: Dict[str, Dict[int, Dict[str, Any]]] = load_pickle(index_path)
        
        # 2. Load term statistics
        term_stats_path = os.path.join(index_dir, "term_stats.json")
        with open(term_stats_path, "r", encoding="utf-8") as f:
            term_stats = json.load(f)
        self.idf: Dict[str, float] = term_stats["idf"]
        
        # 3. Pre-compute document norms (vector magnitudes)
        print("Pre-computing document norms (this may take a moment)...")
        self.doc_norms = self._precompute_doc_norms()
        print(f"Computed norms for {len(self.doc_norms)} documents.")

    def _get_log_tf(self, tf: int) -> float:
        """Calculates log-frequency weight for TF."""
        return (1 + math.log10(tf)) if tf > 0 else 0.0

    def _precompute_doc_norms(self) -> Dict[int, float]:
        """
        Calculates the norm |D| for every document D in the collection.
        |D| = sqrt( sum( (tf_idf_weight)^2 ) )
        """
        doc_norms_squared: Dict[int, float] = {}
        
        for term, idf_score in self.idf.items():
            postings = self.index.get(term)
            if not postings:
                continue
            
            for doc_id, payload in postings.items():
                tf = payload["tf"]
                weight = self._get_log_tf(tf) * idf_score
                doc_norms_squared[doc_id] = doc_norms_squared.get(doc_id, 0.0) + (weight ** 2)
        
        doc_norms = {doc_id: math.sqrt(norm_sq) for doc_id, norm_sq in doc_norms_squared.items()}
        return doc_norms

    def rank(self, query_terms: List[str]) -> Dict[int, float]:
        """
        Takes a list of preprocessed query terms and returns a dict 
        of {doc_id: cosine_similarity_score}
        """
        scores: Dict[int, float] = {}
        if not query_terms:
            return scores

        # --- 1. Calculate Query Vector and Query Norm ---
        query_vector: Dict[str, float] = {}
        query_norm_squared = 0.0
        
        query_tf_counts = Counter(query_terms)
        
        for term, tf in query_tf_counts.items():
            if term in self.idf:
                idf = self.idf[term]
                weight = self._get_log_tf(tf) * idf
                query_vector[term] = weight
                query_norm_squared += weight ** 2
        
        query_norm = math.sqrt(query_norm_squared)
        if query_norm == 0:
            return scores

        # --- 2. Calculate Dot Products ---
        dot_products: Dict[int, float] = {}
        
        for term, query_weight in query_vector.items():
            postings = self.index.get(term)
            if not postings:
                continue
            
            idf = self.idf[term]
            
            for doc_id, payload in postings.items():
                doc_tf = payload["tf"]
                doc_weight = self._get_log_tf(doc_tf) * idf
                dot_products[doc_id] = dot_products.get(doc_id, 0.0) + (query_weight * doc_weight)

        # --- 3. Calculate Final Cosine Similarity ---
        for doc_id, dot_prod in dot_products.items():
            doc_norm = self.doc_norms.get(doc_id)
            if not doc_norm or doc_norm == 0:
                continue
            
            scores[doc_id] = dot_prod / (query_norm * doc_norm)
            
        return scores