import boto3
import json
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any
from config import AWS_REGION, EMBEDDING_MODEL_ID, MODE
from local_clients.vector_db_client import LocalNumpyVectorDBClient

bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name=AWS_REGION
)

def search_local(query_embeddings: np.ndarray, chunk_embeddings: np.ndarray, chunks: pd.DataFrame, topk: int = 5) -> Tuple:
    """Local vector search using numpy"""
    vector_db_client = LocalNumpyVectorDBClient[str, dict[str, Any]]()
    ids = chunks["chunk_id"]
    
    vector_db_client.add(vectors=chunk_embeddings, ids=ids, payloads=chunks.to_dict(orient="records"))
    ids, retrieved_chunks, distances = vector_db_client.search(query_embeddings, topk)
    
    # Convert to numpy array before returning
    return np.array(ids), np.array(retrieved_chunks), np.array(distances)

def search_bedrock(
    query_embeddings: np.ndarray, 
    chunk_embeddings: np.ndarray, 
    chunks: pd.DataFrame,
    topk: int = 5
) -> Tuple[np.ndarray, List[List[Dict]], np.ndarray]:
    """
    Perform semantic search using cosine similarity
    """
    # Normalize embeddings
    query_embeddings_normalized = query_embeddings / np.linalg.norm(query_embeddings, axis=1)[:, np.newaxis]
    chunk_embeddings_normalized = chunk_embeddings / np.linalg.norm(chunk_embeddings, axis=1)[:, np.newaxis]
    
    # Calculate cosine similarities
    similarities = np.dot(query_embeddings_normalized, chunk_embeddings_normalized.T)
    
    # Get top-k indices
    topk_indices = np.argsort(-similarities, axis=1)[:, :topk]
    
    # Get distances (convert similarities to distances)
    distances = 1 - similarities[np.arange(len(similarities))[:, None], topk_indices]
    
    # Get retrieved chunks
    retrieved_chunks = []
    for query_indices in topk_indices:
        query_chunks = [chunks.iloc[idx].to_dict() for idx in query_indices]
        retrieved_chunks.append(query_chunks)
    
    return topk_indices, retrieved_chunks, distances 

def search(query_embeddings: np.ndarray, chunk_embeddings: np.ndarray, chunks: pd.DataFrame, topk: int = 5) -> Tuple:
    """Search using selected method"""
    if MODE["search"] == "local":
        return search_local(query_embeddings, chunk_embeddings, chunks, topk)
    elif MODE["search"] == "bedrock":
        return search_bedrock(query_embeddings, chunk_embeddings, chunks, topk)
    else:
        raise ValueError(f"Unknown search mode: {MODE['search']}") 