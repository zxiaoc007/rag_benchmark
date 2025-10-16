import os
import mlflow

# Paths
TMP_FOLDER = "tmp/dragonball_data"
CORPUS_FILE = "data/Dragonball/data/dragonball_corpus_en_processed.jsonl"
QUERY_FILE = "data/Dragonball/data/dragonball_queries_en_processed.jsonl"

# MLflow settings
MLFLOW_TRACKING_URI = "http://127.0.0.1:8088"
RUN_NAME = "rag_benchmark_run_bedrock2"

# Processing mode
MODE = {
    "embedding": "local",  # or "bedrock"
    "search": "local",     # or "bedrock"
    "rerank": "local",     # or "bedrock"
    "generate": "local"    # or "local"
}

# AWS Bedrock settings
AWS_REGION = "us-east-1"
EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v1"
GENERATION_MODEL_ID = "meta.llama3-70b-instruct-v1:0"

# Local model settings
LOCAL_EMBEDDING_MODEL = "Alibaba-NLP/gte-large-en-v1.5"
LOCAL_EMBEDDING_DEVICE = "cuda:0" 

# Model parameters
EMBEDDING_BATCH_SIZE = 10
SEARCH_TOP_K = 5
RERANK_BATCH_SIZE = 5
RERANK_NUM_PASSES = 1
RERANK_WINDOW_SIZE = 1000
RERANK_STEP = 1000
NUM_RERANK_CHUNKS = 3
GENERATOR_BATCH_SIZE = 1