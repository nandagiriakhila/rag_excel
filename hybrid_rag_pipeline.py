"""
Advanced RAG Pipeline for Excel Knowledge Base

Features:
- Query preprocessing
- Entity extraction for metadata filtering
- Query routing
- Hybrid retrieval (semantic + keyword)
- Cross encoder reranking
- Context construction
- LLM answer generation

"""

import logging
import re
from typing import Dict, Any, Optional
import os 

from config import (
    NEBIUS_API_KEY,
    GEMINI_API_KEY,
    LLM_CHAT_MODEL,
    TOP_K_RESULTS
)

from vector_store import get_vector_store

from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =====================================================
# LLM PROVIDERS
# =====================================================

class LLMProvider:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class OpenAIProvider(LLMProvider):

    def __init__(self, api_key: str, model: str):

        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.getenv("NEBIUS_API_KEY"),
            base_url="https://api.nebius.ai/v1"
        )

        self.model = model

    def generate(self, prompt: str):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content":
                    "Answer only using the provided context."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=1024
        )

        return response.choices[0].message.content
class GeminiProvider(LLMProvider):

    def __init__(self, api_key: str, model: str):

        import google.generativeai as genai

        genai.configure(api_key=api_key)

        self.model = genai.GenerativeModel(model)

    def generate(self, prompt: str):

        response = self.model.generate_content(prompt)

        return response.text


# =====================================================
# RAG PIPELINE
# =====================================================

class Hybrid_RagPipeline:

    MIN_SIMILARITY_THRESHOLD = 0.3

    def __init__(self):
        

        self.vector_store = get_vector_store()

        self.llm = self._init_llm_provider()

        # Reranker model
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-small"
        )

        logger.info("RAG Pipeline initialized")

    # -------------------------------------------------
    # LLM initialization
    # -------------------------------------------------

    def _init_llm_provider(self):
   

    # Primary: Nebius (OpenAI compatible API)
        if NEBIUS_API_KEY:
            return OpenAIProvider(
                api_key=NEBIUS_API_KEY,
                model=LLM_CHAT_MODEL
            )

        # Backup: Gemini
        if GEMINI_API_KEY:
            return GeminiProvider(
                api_key=GEMINI_API_KEY,
                model="gemini-2.0-flash"
            )

        raise ValueError("No LLM API key configured")

    # -------------------------------------------------
    # Query preprocessing
    # -------------------------------------------------

    def preprocess_query(self, query: str):

        expansions = {
            "dept": "department",
            "conf": "conference",
            "pub": "publication",
            "intl": "international",
        }

        q = query.lower()

        for abbr, full in expansions.items():
            q = q.replace(abbr, full)

        return q

    # -------------------------------------------------
    # Query entity extraction
    # -------------------------------------------------

    def extract_query_filters(self, query: str) -> Dict[str, str]:

        filters = {}

        q = query.lower()

        year_match = re.search(r"(19|20)\d{2}", q)
        if year_match:
            filters["year"] = year_match.group()

        pub_types = ["journal", "conference", "book", "patent"]

        for p in pub_types:
            if p in q:
                filters["publication_type"] = p

        faculty_match = re.search(r"dr\.?\s+[a-z]+", q)

        if faculty_match:
            filters["faculty"] = faculty_match.group()

        departments = ["cse", "ece", "eee", "civil", "mechanical"]

        for d in departments:
            if d in q:
                filters["department"] = d

        return filters

    # -------------------------------------------------
    # Query routing
    # -------------------------------------------------

    def route_query(self, query: str):

        q = query.lower()

        if "count" in q or "how many" in q:
            return "filter"

        if "journal" in q or "conference" in q:
            return "hybrid"

        return "semantic"

    # -------------------------------------------------
    # Hybrid retrieval
    # -------------------------------------------------

    def hybrid_retrieve(self, query, top_k, filters=None):

        processed_query = self.preprocess_query(query)

        dense_results = self.vector_store.query(
            query_text=processed_query,
            top_k=top_k * 3,
            filter_metadata=filters
        )

        keyword_results = self.vector_store.keyword_search(
            query_text=processed_query,
            top_k=top_k * 3,
            filter_metadata=filters
        )

        combined_scores = {}

        for i, doc_id in enumerate(dense_results["ids"]):

            score = dense_results["similarities"][i]

            combined_scores[doc_id] = combined_scores.get(doc_id, 0) + score * 0.7

        for i, doc_id in enumerate(keyword_results["ids"]):

            score = keyword_results["scores"][i]

            combined_scores[doc_id] = combined_scores.get(doc_id, 0) + score * 0.3

        ranked = sorted(
            combined_scores,
            key=combined_scores.get,
            reverse=True
        )[:top_k]

        final = {
            "documents": [],
            "metadatas": []
        }

        id_map = {doc: i for i, doc in enumerate(dense_results["ids"])}

        for r in ranked:

            idx = id_map.get(r)

            if idx is not None:

                final["documents"].append(
                    dense_results["documents"][idx]
                )

                final["metadatas"].append(
                    dense_results["metadatas"][idx]
                )

        return final

    # -------------------------------------------------
    # Reranking
    # -------------------------------------------------

    def rerank(self, query, retrieved_docs, top_k):

        docs = retrieved_docs["documents"]

        pairs = [[query, doc] for doc in docs]

        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(scores, docs, retrieved_docs["metadatas"]),
            key=lambda x: x[0],
            reverse=True
        )[:top_k]

        return {
            "documents": [x[1] for x in ranked],
            "metadatas": [x[2] for x in ranked]
        }

    # -------------------------------------------------
    # Context builder
    # -------------------------------------------------

    def build_context(self, docs):

        context = []

        for i, (doc, meta) in enumerate(
                zip(docs["documents"], docs["metadatas"]), 1):

            source = meta.get("source_file", "unknown")

            context.append(
                f"[Record {i}] Source:{source}\n{doc}"
            )

        return "\n\n".join(context)

    # -------------------------------------------------
    # Prompt builder
    # -------------------------------------------------

    

    def build_prompt(self, query: str, context: str) -> str:
  

        prompt = f"""
You are an intelligent data assistant analyzing records from an Excel-based academic database.

The database contains structured information about:

• Faculty
• Departments
• Publications
• Journals
• Conferences
• Books
• Patents
• Research work

----------------------------
DATABASE CONTEXT
----------------------------
{context}

----------------------------
USER QUESTION
----------------------------
{query}

----------------------------
INSTRUCTIONS
----------------------------

1. Answer ONLY using the information present in the database context above.

2. Do NOT invent, infer, or hallucinate information that is not explicitly present.

3. If the question asks for counts or totals:
   - Count all relevant records in the context.

4. If the question asks for lists:
   - List the relevant items clearly.

5. If the question includes filters such as:
   - year
   - faculty name
   - department
   - publication type

   Then ensure the answer only includes records matching those filters.

6. If the answer cannot be found in the provided context, respond with:

   "I do not have that information in the available database records."

7. Present the answer in a clear structured format.

----------------------------
ANSWER
----------------------------
"""

        return prompt

    # -------------------------------------------------
    # Query pipeline
    # -------------------------------------------------

    def query(self,question: str, top_k: Optional[int] = None, 
    return_sources: bool = False):

        logger.info(f"Processing query: {question}")

        filters = self.extract_query_filters(question)

        strategy = self.route_query(question)

        if strategy == "semantic":

            retrieved = self.vector_store.query(
                query_text=question,
                top_k=30
            )

        elif strategy == "filter":

            retrieved = self.vector_store.query(
                query_text=question,
                top_k=30,
                filter_metadata=filters
            )

        else:

            retrieved = self.hybrid_retrieve(
                question,
                30,
                filters
            )

        reranked = self.rerank(
            question,
            retrieved,
            top_k or TOP_K_RESULTS
        )

        context = self.build_context(reranked)

        prompt = self.build_prompt(question, context)

        answer = self.llm.generate(prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": reranked
        }


# =====================================================
# Singleton
# =====================================================

_rag = None


def get_rag():

    global _rag

    if _rag is None:
        _rag = Hybrid_RagPipeline()

    return _rag


def ask(question):

    rag = get_rag()

    return rag.query(question)