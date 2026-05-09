#!/usr/bin/env python3
"""
CLI for the PDF RAG Chatbot.

Usage:
    python cli.py path/to/document.pdf "What is the main topic?"
    python cli.py path/to/document.pdf --interactive
"""

from dotenv import load_dotenv
load_dotenv()

import argparse
import sys
from rag.pdf_loader import load_pdf
from rag.vector_store import VectorStore
from rag.chain import RAGChain
import re


def build_chain(pdf_path: str) -> RAGChain:
    print(f"\n📄 Loading PDF: {pdf_path}")
    chunks = load_pdf(pdf_path)
    print(f"   → {len(chunks)} chunks extracted")

    print("🔢 Embedding chunks (first run downloads ~90MB model)...")
    name = re.sub(r"[^a-z0-9]", "_", pdf_path.lower())[-40:]
    store = VectorStore(name)
    store.clear()
    store.add_chunks(chunks)
    print(f"   → {store.count()} chunks stored in ChromaDB")

    chain = RAGChain(store)
    print("✅ Ready!\n")
    return chain


def main():
    parser = argparse.ArgumentParser(description="PDF RAG Chatbot CLI")
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive chat mode")
    args = parser.parse_args()

    chain = build_chain(args.pdf)

    if args.interactive or not args.question:
        print("💬 Interactive mode — type 'quit' to exit\n")
        print("─" * 60)
        history = []
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue

            result = chain.ask(question, chat_history=history)
            print(f"\n🤖 Assistant:\n{result['answer']}")

            if result["sources"]:
                print(f"\n📎 Sources: pages {set(s['page_num'] for s in result['sources'])}")

            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": result["answer"]})
            print("\n" + "─" * 60)
    else:
        result = chain.ask(args.question)
        print(f"❓ Question: {args.question}\n")
        print(f"🤖 Answer:\n{result['answer']}\n")
        if result["sources"]:
            print(f"📎 From pages: {set(s['page_num'] for s in result['sources'])}")


if __name__ == "__main__":
    main()
