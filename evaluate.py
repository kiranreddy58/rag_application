import os
import json
import re
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rag_app import setup_rag_chain

load_dotenv()

def evaluate():
    chain, retriever = setup_rag_chain()
    qa_path = os.path.join(os.path.dirname(__file__), "data", "qa.json")
    
    with open(qa_path, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)
        
    eval_model = SentenceTransformer('all-MiniLM-L6-v2')
    results = []
    
    for pair in qa_pairs:
        question = pair["question"]
        expected = pair["expected_answer"]
        
        try:
            docs = retriever.invoke(question)
            context = "\n---\n".join([d.page_content for d in docs])
        except Exception as e:
            context = f"Error: {e}"
            docs = []
            
        try:
            generated = chain.invoke(question)
        except Exception as e:
            generated = f"Error: {e}"
        
        try:
            cos_sim = float(cosine_similarity(eval_model.encode([expected]), eval_model.encode([generated]))[0][0])
        except Exception:
            cos_sim = 0.0
            
        exp_words = set(re.findall(r'\b\w{4,}\b', expected.lower()))
        gen_words = set(re.findall(r'\b\w{4,}\b', generated.lower()))
        match_rate = len(exp_words.intersection(gen_words)) / len(exp_words) if exp_words else 1.0
        
        ret_words = set(re.findall(r'\b\w{4,}\b', context.lower()))
        ret_score = len(exp_words.intersection(ret_words)) / len(exp_words) if exp_words else 1.0
        
        results.append({
            "Question": question,
            "Expected": expected,
            "Generated": generated,
            "Sim Score": round(cos_sim, 3),
            "Match Rate": round(match_rate, 3),
            "Retrieval Score": round(ret_score, 3),
            "Context": context
        })
        
        print(f"Q: {question}\nSim: {cos_sim:.3f} | Match: {match_rate:.3f}\n")
        
    df = pd.DataFrame(results)
    print(f"Mean Similarity: {df['Sim Score'].mean():.3f}")
    print(f"Mean Match Rate: {df['Match Rate'].mean():.3f}")
    print(f"Mean Retrieval Score: {df['Retrieval Score'].mean():.3f}")
    
    out_path = os.path.join(os.path.dirname(__file__), "evaluation_results.csv")
    df.to_csv(out_path, index=False)

if __name__ == "__main__":
    evaluate()
