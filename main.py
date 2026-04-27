import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from transformers import pipeline

def answer_question(query, model, index, chunks, generator):
    # 1. RETRIEVE
    query_embedding = model.encode([query]).astype('float32')

    k = 2
    distances, indices = index.search(query_embedding, k)

    retrieved_chunks = [chunks[i] for i in indices[0]]
    context = "\n\n".join(retrieved_chunks)

    # 2. AUGMENT
    prompt_template = f"""
Answer the following question using only the provided context.
If the answer is not in the context, say "I don't have that information."

Context:
{context}

Question:
{query}

Answer:
"""

    # 3. GENERATE
    answer = generator(prompt_template, max_length=100)

    print(f"\n--- CONTEXT ---\n{context}\n")
    return answer[0]['generated_text']


def main():
    # Load document
    with open("my_knowledge.txt") as f:
        knowledge_text = f.read()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=20,
        length_function=len
    )

    chunks = text_splitter.split_text(knowledge_text)

    print(f"We have {len(chunks)} chunks\n")

    # Embeddings
    model = SentenceTransformer('all-MiniLM-L6-v2')
    chunk_embeddings = model.encode(chunks)

    # FAISS
    d = chunk_embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(np.array(chunk_embeddings).astype('float32'))

    print(f"FAISS index created with {index.ntotal} vectors.")

    # Generator model
    generator = pipeline(
        'text2text-generation',
        model='google/flan-t5-small'
    )

    # ---- ONE QUERY ----
    query = "What is the WFH policy?"

    print(f"\nQuery: {query}")
    answer = answer_question(query, model, index, chunks, generator)
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()