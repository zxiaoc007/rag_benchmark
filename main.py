import os
import mlflow
import numpy as np
import pandas as pd
from config import *
from utils.data_utils import load_documents_from_directory, create_chunks
from modules.embedding import get_embeddings, generate_embeddings
from modules.retrieval import search
from modules.reranking import rerank
from modules.generation import generate
from modules.evaluation import (
    preprocess_query_info,
    preprocess_generated_text,
    compute_squad_metrics,
    compute_rouge_metrics,
    compute_retrieval_metrics,
    compute_bleu_score,
    compute_bert_score_metrics,
    run_evaluation
)
from dotenv import load_dotenv
from enum import Enum
from typing import Optional

# Load environment variables from .env file
# AWS credentials will be automatically loaded from environment variables
load_dotenv()

def setup_environment():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if not os.path.exists(TMP_FOLDER):
        os.makedirs(TMP_FOLDER)
        print(f"Folder created: {TMP_FOLDER}")

def load_and_process_data():
    # Load documents and queries
    documents = load_documents_from_directory(CORPUS_FILE)
    queries = load_documents_from_directory(QUERY_FILE)[0:100]
    
    # Save to CSV
    pd.DataFrame(documents).to_csv(f"{TMP_FOLDER}/documents.csv", index=False)
    pd.DataFrame(queries).to_csv(f"{TMP_FOLDER}/queries.csv", index=False)
    
    # Create chunks
    chunks = create_chunks(documents)
    chunks.to_csv(f"{TMP_FOLDER}/chunks.csv", index=False)
    
    return documents, queries, chunks

class PipelineStep(Enum):
    DATA_LOADING = 1
    EMBEDDING = 2
    SEARCH = 3
    RERANK = 4
    GENERATE = 5
    EVALUATE = 6


def run_pipeline(start_step: PipelineStep = PipelineStep.DATA_LOADING, end_step: Optional[PipelineStep] = None):
    """
    Run the RAG pipeline from specified start_step to end_step.
    If end_step is None, run until the end.
    """
    print(f"Starting pipeline from step: {start_step.value}")
    
    # Setup
    setup_environment()
    
    # Initialize variables that might be needed later
    documents = None
    queries = None
    chunks = None
    chunk_embeddings = None
    query_embeddings = None
    retrieved_chunks = None
    rerank_order = None
    
    # DATA LOADING
    if start_step.value <= PipelineStep.DATA_LOADING.value:
        print("=== Running Data Loading step ===")
        documents, queries, chunks = load_and_process_data()
    else:
        print("=== Loading existing data from files ===")
        if os.path.exists(f"{TMP_FOLDER}/chunks.csv"):
            chunks = pd.read_csv(f"{TMP_FOLDER}/chunks.csv")
        if os.path.exists(f"{TMP_FOLDER}/queries.csv"):
            queries = pd.read_csv(f"{TMP_FOLDER}/queries.csv")
    
    # EMBEDDING
    if start_step.value <= PipelineStep.EMBEDDING.value:
        print("=== Running Embedding step ===")
        chunk_embeddings, query_embeddings = generate_embeddings(chunks, queries)
    else:
        print("=== Loading existing embeddings from files ===")
        if os.path.exists(f"{TMP_FOLDER}/chunk_embeddings.npy"):
            chunk_embeddings = np.load(f"{TMP_FOLDER}/chunk_embeddings.npy")
        if os.path.exists(f"{TMP_FOLDER}/query_embeddings.npy"):
            query_embeddings = np.load(f"{TMP_FOLDER}/query_embeddings.npy")
    
    if end_step == PipelineStep.EMBEDDING:
        return
    
    # SEARCH
    if start_step.value <= PipelineStep.SEARCH.value:
        print("=== Running Search step ===")
        ids, retrieved_chunks, distances = search(
            query_embeddings, 
            chunk_embeddings,
            chunks,
            topk=SEARCH_TOP_K
        )
        np.save(f"{TMP_FOLDER}/retrieved_chunks.npy", retrieved_chunks)
    else:
        print("=== Loading existing search results from files ===")
        if os.path.exists(f"{TMP_FOLDER}/retrieved_chunks.npy"):
            retrieved_chunks = np.load(f"{TMP_FOLDER}/retrieved_chunks.npy", allow_pickle=True)
    
    # RERANK
    if start_step.value <= PipelineStep.RERANK.value:
        print("=== Running Rerank step ===")
        query_inputs = pd.read_csv(f'{TMP_FOLDER}/queries.csv')['input']
        rerank_order = rerank(query_inputs, retrieved_chunks)
        np.save(f"{TMP_FOLDER}/rerank_order.npy", rerank_order)
    else:
        print("=== Loading existing rerank results from files ===")
        if os.path.exists(f"{TMP_FOLDER}/rerank_order.npy"):
            rerank_order = np.load(f"{TMP_FOLDER}/rerank_order.npy")
    
    # GENERATE
    if start_step.value <= PipelineStep.GENERATE.value:
        print("=== Running Generate step ===")
        query_inputs = pd.read_csv(f"{TMP_FOLDER}/queries.csv")["input"]
        
        # Convert retrieved_chunks to numpy array and ensure proper shape
        retrieved_chunks_array = np.array(retrieved_chunks, dtype=object)
        rerank_order_array = np.array(rerank_order)
        
        # Get reranked context
        num_rerank_chunks = 3
        rerank_context = []
        for i in range(len(retrieved_chunks_array)):
            rerank_context.append([
                retrieved_chunks_array[i][j] 
                for j in rerank_order_array[i][:num_rerank_chunks]
            ])
        
        generated_text, generated_logits = generate(
            query_inputs, 
            rerank_context,
            batch_size=GENERATOR_BATCH_SIZE
        )
        
        # Save results
        generated_text_df = pd.DataFrame(generated_text, columns=["generated_text"])
        generated_text_df.to_csv(f"{TMP_FOLDER}/generated_text.csv", index=False)
        np.save(f"{TMP_FOLDER}/generated_logits.npy", generated_logits)
    else:
        print("=== Loading existing generation results from files ===")
        if os.path.exists(f"{TMP_FOLDER}/generated_text.csv"):
            generated_text = pd.read_csv(f"{TMP_FOLDER}/generated_text.csv")

    
    # EVALUATE
    if start_step.value <= PipelineStep.EVALUATE.value:
        print("=== Running Evaluation step ===")
        # Load necessary data
        query_info = pd.read_csv(f"{TMP_FOLDER}/queries.csv")
        query_info = preprocess_query_info(query_info)
        
        generated_text = pd.read_csv(f"{TMP_FOLDER}/generated_text.csv")
        generated_text = preprocess_generated_text(generated_text)
        generated_text["id"] = query_info["id"].astype(str)
        
        chunk_info = pd.read_csv(f"{TMP_FOLDER}/chunks.csv")
        retrieved_chunks = np.load(f"{TMP_FOLDER}/retrieved_chunks.npy", allow_pickle=True)
        rerank_order = np.load(f"{TMP_FOLDER}/rerank_order.npy")

        # Run evaluation
        # Updated metrics list
        metrics = ['squad', 'rouge', 'retrieval', 'bleu', 'bert_score', 'auto_eval']
        
        results = run_evaluation(metrics, query_info, generated_text, retrieved_chunks, rerank_order, TMP_FOLDER)

        # Save results to file
        np.save(f"{TMP_FOLDER}/results.npy", results)

        print("All done! Evaluation results: ", results)
        
        with mlflow.start_run(run_name=RUN_NAME) as run:
            for metric_name, metric_value in results.items():
                if metric_value:
                    metric_value['run_name'] = RUN_NAME
                    mlflow.log_dict(metric_value, f"{metric_name}.json")
    
    print("Pipeline completed successfully!")

if __name__ == "__main__":
    # Example usage:
    # Run full pipeline
    run_pipeline(start_step=PipelineStep.EVALUATE)
    
    # Or run from a specific step
    # run_pipeline(start_step=PipelineStep.EVALUATE)