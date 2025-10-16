import boto3
import json
import numpy as np
from typing import List, Dict
from tenacity import retry, stop_after_attempt, wait_exponential
from config import AWS_REGION, GENERATION_MODEL_ID, MODE
from local_clients.rerank_client.local_rerank_client import LocalRerankClient
from omegaconf import OmegaConf

bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name=AWS_REGION
)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    reraise=True
)
def rerank_single(query: str, chunk: str) -> float:
    """
    Rerank a single chunk using Bedrock's LLM
    """
    prompt = f"""
    Rate the relevance of the following passage to the query on a scale of 0 to 10.
    Query: {query}
    Passage: {chunk}
    Provide only the numerical score.
    """
    
    body = json.dumps({
        "prompt": prompt,
        "max_tokens": 10,
        "temperature": 0.0
    })
    
    response = bedrock.invoke_model(
        modelId=GENERATION_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json"
    )
    
    response_body = json.loads(response['body'].read().decode('utf-8'))
    try:
        score = float(response_body['completion'].strip())
        return min(max(score, 0), 10)  # Ensure score is between 0 and 10
    except:
        return 0.0

def rerank_bedrock(
    queries: List[str], 
    chunks: List[List[Dict]], 
    batch_size: int = 5
) -> np.ndarray:
    """
    Rerank chunks using Bedrock's LLM
    """
    rerank_scores = []
    
    for query, query_chunks in zip(queries, chunks):
        chunk_scores = []
        for chunk in query_chunks:
            try:
                score = rerank_single(query, chunk['text'])
                chunk_scores.append(score)
            except Exception as e:
                print(f"Error in reranking: {e}")
                chunk_scores.append(0.0)
        
        rerank_scores.append(chunk_scores)
    
    rerank_scores = np.array(rerank_scores)
    rerank_order = np.argsort(-rerank_scores, axis=1)
    return rerank_order 

def rerank_local(queries: List[str], chunks: List[List[Dict]], batch_size: int = 5) -> np.ndarray:
    """Local reranking using existing client"""
    config = OmegaConf.load("local_clients/config.yaml")
    rerank_client = LocalRerankClient(config.rag.rerank)
    
    return rerank_client.rerank_batch(
        queries=queries,
        chunks=[[c["text"] for c in retrieved_chunk] for retrieved_chunk in chunks],
        batch_size=batch_size,
        num_passes=1,
        window_size=1000,
        step=1000
    )

def rerank(queries: List[str], chunks: List[List[Dict]], batch_size: int = 5) -> np.ndarray:
    """Rerank using selected method"""
    if MODE["rerank"] == "local":
        return rerank_local(queries, chunks, batch_size)
    elif MODE["rerank"] == "bedrock":
        return rerank_bedrock(queries, chunks, batch_size)
    else:
        raise ValueError(f"Unknown rerank mode: {MODE['rerank']}") 