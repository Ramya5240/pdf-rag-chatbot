"""
RAG Chain: Retrieval-Augmented Generation.

Flow:
  1. Embed the user's question
  2. Retrieve top-k most relevant chunks from ChromaDB
  3. Build a prompt: [system] + [retrieved context] + [question]
  4. Claude generates a grounded answer with page citations

Why RAG beats plain LLM:
  - Claude's knowledge is frozen at training cutoff
  - RAG gives it YOUR document as live context
  - Answers are grounded — Claude cites the actual text
  - Hallucinations drop dramatically because Claude is forced to use provided text
"""

import os
from typing import List, Dict, Optional

import anthropic
from dotenv import load_dotenv

load_dotenv()

CLAUDE_MODEL = "claude-haiku-4-5-20251001"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based strictly on the provided document context.

Rules:
- Only use information from the provided context chunks to answer
- Always cite the page number(s) where you found the information (e.g. "According to page 3...")
- If the context doesn't contain enough information to answer, say so clearly — don't make things up
- Keep answers clear and concise
- If multiple chunks are relevant, synthesize them into a coherent answer
"""


class RAGChain:
    """
    The core RAG pipeline.
    Combines a VectorStore (retrieval) with Claude (generation).
    """

    def __init__(self, vector_store, api_key: Optional[str] = None):
        self.vector_store = vector_store
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    def ask(
        self,
        question: str,
        top_k: int = 5,
        chat_history: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Answer a question using retrieved context.

        Returns:
            {
                "answer": str,
                "sources": list of {text, page_num, score},
                "context_used": str
            }
        """
        # Step 1: Retrieve relevant chunks
        sources = self.vector_store.query(question, top_k=top_k)

        if not sources:
            return {
                "answer": "I couldn't find any relevant content in the document for your question.",
                "sources": [],
                "context_used": "",
            }

        # Step 2: Build context string with page citations
        context_parts = []
        for i, chunk in enumerate(sources, 1):
            context_parts.append(
                f"[Chunk {i} — Page {chunk['page_num']} — Relevance: {chunk['score']}]\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        # Step 3: Build messages
        messages = []

        # Include chat history for multi-turn conversations
        if chat_history:
            for turn in chat_history[-6:]:  # last 3 exchanges (6 messages)
                messages.append(turn)

        # Add current question with context
        user_message = f"""Context from the document:

{context}

---

Question: {question}"""

        messages.append({"role": "user", "content": user_message})

        # Step 4: Generate with Claude
        response = self.client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
        )

        answer = response.content[0].text

        return {
            "answer": answer,
            "sources": sources,
            "context_used": context,
        }
