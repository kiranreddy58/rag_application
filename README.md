# Specialized Cricket Analysis RAG & Evaluation Framework

[![Project Video Overview](thumbnail.png)](https://drive.google.com/file/d/1LVXCyBqB5yf_j-jB8c-TY-IAiV1NGaUf/view?usp=sharing)
*(Click the image above to view the video overview)*

## 1. Chosen Domain and Dataset
**Domain:** Niche Cricket Analytics & Mechanics (History, Batting Techniques, Bowling Variations, Fielding Strategies, and the Decision Review System).
**Dataset:** The knowledge base consists of five highly specialized text documents. These were carefully curated to serve as a dense, domain-specific corpus that tests an LLM's capacity to extract precise sports mechanics and historical facts, explicitly avoiding generic or unstructured public datasets.

## 2. RAG Pipeline Design
The system (`rag_app.py`) is designed for maximum factual retrieval while preventing hallucinations:
- **Chunking Strategy:** `RecursiveCharacterTextSplitter` from LangChain is used with `chunk_size=1000` and `chunk_overlap=200`. This relatively large chunk size ensures complex cricketing concepts (like the LBW rule or "googly" mechanics) aren't prematurely split, preserving semantic meaning.
- **Embedding Model:** `all-MiniLM-L6-v2` via HuggingFace. Chosen for its balance of high-speed local CPU inference and excellent semantic clustering for English text.
- **Retrieval Strategy:** Top-K (`k=3`) dense vector similarity search utilizing a local `FAISS` index. This guarantees that only the top 3 most semantically relevant paragraphs are passed to the context window.
- **Generation:** Groq's high-speed `llama-3.1-8b-instant` API model handles synthesis. It is strictly prompted to return "I don't know" if the provided context lacks the factual answer, completely isolating RAG performance from the LLM's baseline memory.

## 3. Evaluation Framework
Our automated `evaluate.py` framework tests 15 targeted questions from a golden JSON dataset. To thoroughly audit the RAG pipeline, we isolate "generation failures" from "retrieval failures" using three creative metrics:

* **Cosine Similarity (Semantic Meaning):** We encode both the generated answer and the expected ground-truth answer using `SentenceTransformers`. We then compute the Cosine Similarity. This captures if the model correctly understood the *nuance* of the question, even if phrasing differs.
* **Keyword Match Rate (Strict Factual Pass/Fail):** This metric extracts significant words (length ≥ 4) from the expected answer and checks what percentage of them physically appear in the generated output. It ensures hard facts (like "Australia" or "Hawk-Eye") are explicitly present.
* **Retrieval Target Score (Isolating the Retriever):** Before the LLM generates anything, this metric checks if the expected keywords even successfully made it into the retrieved Top-K FAISS context chunks. If this score is low, the pipeline's FAISS retriever failed. If this score is 1.0 but the Keyword Match is 0.0, the LLM generator failed. 

### Sample Evaluation Results
Across the 15 queries on the dataset, our automated system recorded:
- **Mean Cosine Similarity:** *~0.56* 
- **Mean Keyword Match Rate:** *~0.37*
- **Mean Retrieval Score:** *~0.60*
*Additionally, all outputs are cleanly logged to `evaluation_results.csv` for human qualitative scoring out of 5 (Coherence, Completeness, Factual Correctness).*

## 4. Challenges Encountered & Lessons Learned
- **Model Decommissioning & Rate Limits:** Originally utilizing older models, we encountered API deprecation mid-development. We successfully refactored the pipeline to dynamically swap to `llama-3.1-8b-instant`. We learned the vital importance of decoupling the vector DB architecture from the specific LLM endpoint.
- **RAG Hallucination Guardrails:** A major challenge was the LLM attempting to answer cricket questions using its pre-trained weighting rather than our chunks. We aggressively engineered the LangChain prompt to return "I don't know." Observing the LLM correctly refuse to answer when the chunking algorithm missed the target paragraph was a massive success in building a trustworthy RAG.
- **Evaluating Generation vs. Retrieval:** Initially, when an answer was poor, we didn't know if the LLM misunderstood the text or if FAISS returned the wrong text entirely. Creatively designing the "Retrieval Target Score" explicitly solved this by auditing the context chunks *before* text generation occurred.

---

## Commands to Run
1. Rename `.env.example` or simply create a `.env` file containing `GROQ_API_KEY=your_key`
2. Install dependencies: `pip install -r requirements.txt`
3. To chat interactively: `python rag_app.py`
4. To run the automated evaluation suite: `python evaluate.py`
