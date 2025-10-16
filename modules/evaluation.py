import numpy as np
import pandas as pd
from typing import Dict, Set
import re
import ast
from evaluate import load as hf_evaluate_load
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from bert_score import score as bert_score
import os
from omegaconf import OmegaConf
from openai import OpenAI

CITATION_PATTERN = r"\[(.*?)\]"

def extract_citations(text: str) -> Set[str]:
    extracted = re.search(CITATION_PATTERN, text)
    extracted = extracted.group(0) if extracted else None
    if extracted:
        extracted = {
            x.strip() for x in extracted.replace("[", "").replace("]", "").split(",")
        }
    return extracted

def gather_citations(answer: Dict[str, str]) -> Set[str]:
    citations = []
    for provenance in answer["provenance"]:
        citations.append(f"{provenance['id']}")
    return set(citations)

def preprocess_query_info(query_info: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess query info by handling the output field and extracting citations
    """
    # Create a copy to avoid modifying the original
    df = query_info.copy()
    
    # Convert output to dict if it's a string
    if df['output'].dtype == 'O':
        df["output"] = df["output"].apply(lambda x: 
            ast.literal_eval(x) if isinstance(x, str) else x
        )
    
    # Extract ground truth citations
    df["ground_truth_citations"] = df["output"].apply(gather_citations)
    
    # Ensure id is string type
    df["id"] = df["id"].astype(str)
    
    return df

def preprocess_generated_text(generated_text: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess generated text by extracting citations and cleaning the text
    """
    # Create a copy to avoid modifying the original
    df = generated_text.copy()
    
    df["generated_text"] = df["generated_text"].fillna("")

    # Extract citations
    df["citations"] = df["generated_text"].apply(extract_citations)
    
    # Clean and extract prediction text
    df["prediction_text"] = (
        df["generated_text"]
        .str.lstrip("Answer:")
        .str.replace(CITATION_PATTERN, "", regex=True)
        .str.strip()
    )
    
    return df

def compute_squad_metrics(
    query_info: pd.DataFrame, 
    generated_text: pd.DataFrame
) -> Dict:
    metric_calculator = hf_evaluate_load("squad_v2")
    return metric_calculator.compute(
        predictions=create_prediction_list(generated_text),
        references=create_reference_list(query_info),
    )

def compute_rouge_metrics(
    query_info: pd.DataFrame, 
    generated_text: pd.DataFrame
) -> Dict:
    metric_calculator = hf_evaluate_load("rouge")
    
    references = [ref["answers"][0]["text"] for ref in create_reference_list(query_info)]
    predictions = generated_text["prediction_text"].tolist()
    
    results = metric_calculator.compute(predictions=predictions, references=references)
    return {k: float(v) for k, v in results.items()}

def compute_retrieval_metrics(
    query_info: pd.DataFrame, 
    retrieved_chunks: np.ndarray, 
    rerank_order: np.ndarray, 
    topk: int = 5
) -> Dict:
    results = {}
    precisions = []
    recalls = []
    
    for i, (_, row) in enumerate(query_info.iterrows()):
        ground_truth_citations = row["ground_truth_citations"]
        
        retrieved_doc_ids = set()
        for j in range(topk):
            chunk = retrieved_chunks[i][j]
            retrieved_doc_ids.add(chunk["doc_id"])
        
        if len(retrieved_doc_ids) > 0:
            precision = len(ground_truth_citations.intersection(retrieved_doc_ids)) / len(retrieved_doc_ids)
            recall = len(ground_truth_citations.intersection(retrieved_doc_ids)) / len(ground_truth_citations) if len(ground_truth_citations) > 0 else 0
        else:
            precision = recall = 0
            
        precisions.append(precision)
        recalls.append(recall)
    
    results["precision"] = np.mean(precisions)
    results["recall"] = np.mean(recalls)
    
    return results

def compute_bleu_score(
    query_info: pd.DataFrame, 
    generated_text: pd.DataFrame
) -> Dict:
    references = []
    hypotheses = []
    
    for i, (_, row) in enumerate(query_info.iterrows()):
        ref = ast.literal_eval(row["output"])["answers"][0] if isinstance(row["output"], str) else row["output"]["answers"][0]
        ref_tokens = ref.split()
        references.append([ref_tokens])
        
        hyp = generated_text.iloc[i]["prediction_text"]
        hyp_tokens = hyp.split()
        hypotheses.append(hyp_tokens)
    
    smoothie = SmoothingFunction().method1
    bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smoothie)
    
    return {"bleu": bleu_score}

def compute_bert_score_metrics(
    query_info: pd.DataFrame, 
    generated_text: pd.DataFrame
) -> Dict:
    references = [ref["answers"][0]["text"] for ref in create_reference_list(query_info)]
    predictions = generated_text["prediction_text"].tolist()
    
    P, R, F1 = bert_score(predictions, references, lang="en", verbose=True)
    
    return {
        "bert_score_precision": P.mean().item(),
        "bert_score_recall": R.mean().item(),
        "bert_score_f1": F1.mean().item()
    }

def create_reference_list(query_info: pd.DataFrame) -> list[Dict]:
    def extract_answers(output: Dict[str, str]) -> Dict[str, str]:
        provenance: Dict = output["provenance"]
        # provenance: Dict = ast.literal_eval(output)["provenance"]

        assert len(provenance) == 1
        
        text = output["answers"][0]
        # text = ast.literal_eval(output)["answers"][0]

        return [{
            "answer_start": provenance[0]["id"][0],
            "text": text,
        }]

    ref = query_info.copy()
    ref["answers"] = ref["output"].apply(extract_answers)
    return ref[["id", "answers"]].to_dict(orient="records")

def create_prediction_list(generated_text: pd.DataFrame) -> list[Dict]:
    return (
        generated_text[["prediction_text", "id"]]
        .assign(no_answer_probability=0.0)
        .to_dict(orient="records")
    )

def run_evaluation(metrics, query_info, generated_text, retrieved_chunks, rerank_order, TMP_FOLDER):
    # Gather requested results
    results = {}
    for eval_metric_name in metrics:
        try:
            if eval_metric_name == 'squad':
                results[eval_metric_name] = compute_squad_metrics(query_info, generated_text)
                print("Squad metrics computed")
            elif eval_metric_name == 'rouge':
                results[eval_metric_name] = compute_rouge_metrics(query_info, generated_text)
                print("Rouge metrics computed")
            elif eval_metric_name == 'retrieval':
                results[eval_metric_name] = compute_retrieval_metrics(query_info, retrieved_chunks, rerank_order)
                print("Retrieval metrics computed")
            elif eval_metric_name == 'bleu':
                results[eval_metric_name] = compute_bleu_score(query_info, generated_text)
                print("Bleu score computed")
            elif eval_metric_name == 'bert_score':
                results[eval_metric_name] = compute_bert_score_metrics(query_info, generated_text)
                print("Bert score metrics computed")
            elif eval_metric_name == "auto_eval":
                results[eval_metric_name] = auto_evaluation(query_info, generated_text, TMP_FOLDER)
        except Exception as e:
            print(f"Error computing {eval_metric_name} metrics: {str(e)}")
            results[eval_metric_name] = {}
    return results

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# no need if reference answer exists
def openai_extractor():
    pass
def openai_checker(query, reference_asnwer, generated_answer, documents):
    prompt = f"""
    Question: {query}

    Gold Answer: {reference_asnwer}

    Generated Answer: {generated_answer}

    Context: {documents}

    Evaluate whether the generated answer is accurate and complete based on the gold answer and the context. Reply with "Correct" or "Incorrect", and briefly explain why.
    """
    response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": prompt}
    ],
    temperature=0
    )

    reply = response.choices[0].message.content
    return reply

def auto_evaluation(query_info: pd.DataFrame, 
    generated_text: pd.DataFrame, TMP_FOLDER) -> Dict:
    print(" === auto evaluating ===")
    config = OmegaConf.load("local_clients/config.yaml")
    extractor = config.rag.evaluator.extractor_model_name
    checker = config.rag.evaluator.checker_model_name
    openai_models = ['gpt-4o']
    if extractor in openai_models:
        openai_extractor()
    if checker in openai_models:
        references = []
        hypotheses = []
        queries = []
        documents = []
        for i, (_, row) in enumerate(query_info.iterrows()):
            ref = ast.literal_eval(row["output"])["answers"][0] if isinstance(row["output"], str) else row["output"]["answers"][0]
            references.append(ref)
            
            hyp = generated_text.iloc[i]["prediction_text"]
            hypotheses.append(hyp)
            
            queries.append(row["input"])

            d = ast.literal_eval(row["output"])["provenance"][0]["text"] if isinstance(row["output"], str) else row["output"]["provenance"][0]["text"]
            documents.append(d)
        
        all = [queries, references, hypotheses, documents]
        correct = 0
        auto_eval_results = []
        for t in zip(queries, references, hypotheses, documents):
            reply = openai_checker(*t)
            if reply.split(".")[0].strip().lower()=="correct":
                correct += 1
            auto_eval_results.append((t[1], t[2], reply, t[0], t[3]))
        pd.DataFrame(auto_eval_results, columns=['reference_answer', 'generated_answer', 'evaluation', 'query', 'documents']).to_csv(f"{TMP_FOLDER}/auto_eval_results.csv", index=False)

        return {"correct_percentage": correct/len(queries)}
    
    