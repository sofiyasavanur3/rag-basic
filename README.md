# RAG Basic (Local Retrieval-Augmented Generation)

## What this project is

This is a simple local **RAG (Retrieval-Augmented Generation)** system.

What that means:

* You give it a text file (`my_knowledge.txt`)
* It breaks the text into chunks
* Converts chunks into embeddings (numbers)
* Stores them in a search index (FAISS)
* When you ask a question:

  * It finds the most relevant chunks
  * Feeds them to a language model
  * Generates an answer based only on your data

---

## How it works (simple flow)

1. **Load data**

   * Reads `my_knowledge.txt`

2. **Split text**

   * Uses LangChain text splitter

3. **Create embeddings**

   * Uses Sentence Transformers (`all-MiniLM-L6-v2`)

4. **Store in FAISS**

   * Enables fast similarity search

5. **Query**

   * Convert question → embedding
   * Retrieve top chunks
   * Send to model (FLAN-T5)
   * Generate answer

---

## Tech stack

* Python
* LangChain (text splitting)
* Sentence Transformers (embeddings)
  https://www.sbert.net/
* FAISS (vector search)
  https://github.com/facebookresearch/faiss
* Hugging Face Transformers (generation)
  https://huggingface.co/docs/transformers

---

## Setup (using uv)

Install dependencies:

```bash
uv add transformers sentence-transformers faiss-cpu langchain
```

---

## Run the project

```bash
uv run python main.py
```

First run will download models (takes a bit of time).

---

## Example query

```text
Query: What is the WFH policy?
```

Output:

```text
Answer: All employees are eligible for a hybrid WFH schedule.
```

---

## Project structure

```text
rag-basic/
│── main.py
│── my_knowledge.txt
│── pyproject.toml
│── uv.lock
```

---

## Key idea (important)

This project does **NOT** train a model.

Instead it:

* retrieves relevant information
* and helps the model answer correctly

This avoids hallucination and keeps answers grounded in your data.

---

## Limitations

* Works on small datasets only
* Uses a small model (not very powerful)
* No UI (terminal only)

---

## Next improvements

* Add better models (e.g. larger LLMs)
* Use OpenAI or local LLMs (like Llama)
* Add Streamlit UI
* Store index on disk
* Add multiple documents

---

## Author

Built as a beginner-friendly RAG example.
