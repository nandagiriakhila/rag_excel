"""
RAG Pipeline module for the Excel RAG System.
Handles query processing, retrieval, and LLM-based answer generation.
User Question
     │
     ▼
Query Preprocessing
(preprocess_query)
     │
     ▼
Vector Similarity Search
(vector_store.query)
     │
     ▼
Similarity Filtering
(MIN_SIMILARITY_THRESHOLD)
     │
     ▼
Context Formatting
(format_context)
     │
     ▼
Prompt Creation
(build_prompt)
     │
     ▼
LLM Generation
(OpenAI / Gemini)
     │
     ▼
Return Answer + Sources
"""

import logging
import math
from typing import List, Dict, Any, Optional

from config import (
    LLM_MODEL,
    OPENAI_API_KEY,
    GOOGLE_API_KEY,
    TOP_K_RESULTS
)
from vector_store import get_vector_store

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMProvider:
    """Abstract base for LLM providers."""
    
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider."""
    
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model
    
    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant that answers questions based on the provided context. "
                        "IMPORTANT: Only answer based on the information given in the context. "
                        "If the information is not available in the context, clearly state that you don't have "
                        "that information. Do not make up or infer information that isn't explicitly provided."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1024
        )
        return response.choices[0].message.content


class GeminiProvider(LLMProvider):
    """Google Gemini LLM provider."""
    
    def __init__(self, api_key: str, model: str):
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            model,
            system_instruction=(
                "You are a helpful assistant that answers questions based on the provided context. "
                "IMPORTANT: Only answer based on the information given in the context. "
                "If the information is not available in the context, clearly state that you don't have "
                "that information. Do not make up or infer information that isn't explicitly provided."
            )
        )
    
    def generate(self, prompt: str) -> str:
        response = self.model.generate_content(prompt)
        return response.text


class RAGPipeline:
    """RAG Pipeline for querying Excel data."""
    
    # Minimum similarity threshold (below this, results are considered irrelevant)
    MIN_SIMILARITY_THRESHOLD = 0.3
    
    def __init__(
        self,
        llm_provider: str = None,
        llm_model: str = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            llm_provider: LLM provider ('openai' or 'gemini').
            llm_model: Model name to use.
        """
        self.llm_provider_name = llm_provider or LLM_PROVIDER
        self.llm_model = llm_model or LLM_MODEL
        
        # Initialize vector store
        self.vector_store = get_vector_store()
        
        # Initialize LLM provider
        self.llm = self._init_llm_provider()
        
        logger.info(f"RAG Pipeline initialized with {self.llm_provider_name} ({self.llm_model})")
    
    def preprocess_query(self, query: str) -> str:
        """
        Preprocess query to improve semantic search results.
        Expands abbreviations and adds context keywords.
        
        Args:
            query: Raw user query.
            
        Returns:
            Preprocessed query optimized for semantic search.
        """
        # Common abbreviations in academic/publication context
        expansions = {
            'dept': 'department',
            'pub': 'publication',
            'conf': 'conference',
            'vol': 'volume',
            'no': 'number',
            'intl': 'international',
            'natl': 'national',
        }
        
        processed = query.lower()
        for abbrev, full in expansions.items():
            processed = processed.replace(f' {abbrev} ', f' {full} ')
            processed = processed.replace(f' {abbrev}.', f' {full}.')
        
        return processed
    
    def _init_llm_provider(self) -> LLMProvider:
        """Initialize the appropriate LLM provider."""
        if self.llm_provider_name.lower() == 'openai':
            if not OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not set")
            return OpenAIProvider(OPENAI_API_KEY, self.llm_model)
        
        elif self.llm_provider_name.lower() == 'gemini':
            if not GOOGLE_API_KEY:
                raise ValueError("GOOGLE_API_KEY is not set")
            return GeminiProvider(GOOGLE_API_KEY, self.llm_model)
        
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider_name}")
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        filter_metadata: Dict[str, str] = None
    ) -> Dict[str, Any]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User's question.
            top_k: Number of results to retrieve.
            filter_metadata: Optional metadata filter.
            
        Returns:
            Dictionary with retrieved documents and metadata.
        """
        top_k = top_k or TOP_K_RESULTS
        
        # Preprocess the query for better semantic matching
        processed_query = self.preprocess_query(query)
        
        # Retrieve more results initially, then filter by relevance
        results = self.vector_store.query(
            query_text=processed_query,
            top_k=top_k * 2,  # Get more results to filter
            filter_metadata=filter_metadata
        )
        
        # Use pre-calculated similarities from vector store
        similarities = results.get('similarities', [])
        
        # Filter by minimum similarity threshold
        filtered_results = {
            'ids': [],
            'documents': [],
            'metadatas': [],
            'distances': [],
            'similarities': []
        }
        
        for i, similarity in enumerate(similarities):
            if similarity >= self.MIN_SIMILARITY_THRESHOLD:
                filtered_results['ids'].append(results['ids'][i])
                filtered_results['documents'].append(results['documents'][i])
                filtered_results['metadatas'].append(results['metadatas'][i])
                filtered_results['distances'].append(results['distances'][i])
                filtered_results['similarities'].append(similarity)
                
                # Stop if we have enough results
                if len(filtered_results['ids']) >= top_k:
                    break
        
        logger.info(f"Retrieved {len(filtered_results['ids'])} relevant documents (filtered from {len(results.get('ids', []))}, threshold: {self.MIN_SIMILARITY_THRESHOLD})")
        
        return filtered_results
    
    def format_context(self, retrieved_docs: Dict[str, Any]) -> str:
        """
        Format retrieved documents into context for the LLM.
        
        Args:
            retrieved_docs: Dictionary with retrieved documents.
            
        Returns:
            Formatted context string.
        """
        if not retrieved_docs['documents']:
            return "No relevant information found in the database."
        
        context_parts = []
        similarities = retrieved_docs.get('similarities', [])
        
        for i, (doc, metadata) in enumerate(zip(
            retrieved_docs['documents'],
            retrieved_docs['metadatas']
        ), 1):
            # Use pre-calculated similarity
            similarity = similarities[i-1] if i-1 < len(similarities) else 0
            
            # Get source info
            source_file = metadata.get('source_file', 'Unknown')
            source_sheet = metadata.get('source_sheet', 'Unknown')
            
            # Format with clear structure
            context_parts.append(
                f"[Record {i}] (Relevance: {similarity:.0%})\n"
                f"Source: {source_file} - Sheet: {source_sheet}\n"
                f"Data: {doc}\n"
            )
        
        return "\n".join(context_parts)
    
    def build_prompt(self, query: str, context: str) -> str:
        """
        Build the prompt for the LLM.
        
        Args:
            query: User's question.
            context: Formatted context from retrieved documents.
            
        Returns:
            Complete prompt string.
        """
        prompt = f"""You are analyzing data from an Excel database containing academic publications, journals, conferences, patents, and books.

CONTEXT FROM DATABASE:
{context}

USER QUESTION: {query}

INSTRUCTIONS:
1. Answer based ONLY on the information provided in the context above.
2. If the context contains relevant information, provide a clear and comprehensive answer.
3. If asked about counts, list all matching items with their details.
4. If asked about specific faculty, departments, or publications, extract and present that information clearly.
5. If the information is not in the context, say "I don't have that specific information in the available data."
6. When citing information, mention the source (file/sheet) when helpful.

ANSWER:"""
        
        return prompt
    
    def query(
        self,
        question: str,
        top_k: int = None,
        filter_metadata: Dict[str, str] = None,
        return_sources: bool = True
    ) -> Dict[str, Any]:
        """
        Execute a RAG query: retrieve relevant docs and generate an answer.
        
        Args:
            question: User's question.
            top_k: Number of documents to retrieve.
            filter_metadata: Optional metadata filter.
            return_sources: Whether to include source documents in response.
            
        Returns:
            Dictionary with answer and optionally source documents.
        """
        logger.info(f"Processing query: {question[:100]}...")
        
        # Step 1: Retrieve relevant documents
        retrieved = self.retrieve(question, top_k, filter_metadata)
        
        # Step 2: Format context
        context = self.format_context(retrieved)
        
        # Step 3: Build prompt
        prompt = self.build_prompt(question, context)
        
        # Step 4: Generate answer
        try:
            answer = self.llm.generate(prompt)
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            answer = f"Error generating response: {str(e)}"
        
        # Build response
        response = {
            'question': question,
            'answer': answer,
            'num_sources': len(retrieved['documents']),
        }
        
        if return_sources:
            # Use pre-calculated similarities
            similarities = retrieved.get('similarities', [])
            response['sources'] = [
                {
                    'document': doc,
                    'metadata': meta,
                    'distance': dist,
                    'similarity': similarities[i] if i < len(similarities) else 0
                }
                for i, (doc, meta, dist) in enumerate(zip(
                    retrieved['documents'],
                    retrieved['metadatas'],
                    retrieved['distances']
                ))
            ]
        
        logger.info(f"Query completed. Retrieved {response['num_sources']} sources.")
        
        return response
    
    def query_simple(self, question: str) -> str:
        """
        Simple query that returns just the answer string.
        
        Args:
            question: User's question.
            
        Returns:
            Answer string.
        """
        result = self.query(question, return_sources=False)
        return result['answer']


# Singleton instance
_rag_pipeline: Optional[RAGPipeline] = None


def get_rag_pipeline() -> RAGPipeline:
    """Get or create the RAG pipeline singleton."""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline


def ask(question: str, top_k: int = None) -> Dict[str, Any]:
    """
    Convenience function to ask a question.
    
    Args:
        question: User's question.
        top_k: Number of sources to retrieve.
        
    Returns:
        Dictionary with answer and sources.
    """
    pipeline = get_rag_pipeline()
    return pipeline.query(question, top_k=top_k)
