from tqdm.autonotebook import tqdm
import json
from typing import Any
import pandas as pd
import numpy as np
import os
import mlflow


tmp_folder = "tmp/dragonball_data"

# Use the fluent API to set the tracking uri and the active experiment
mlflow.set_tracking_uri("http://127.0.0.1:8088")
# mlflow.set_experiment("rag_benchmark")
run_name = "rag_benchmark_run_7"

# Check if the folder exists
if not os.path.exists(tmp_folder):
    # Create the folder if it doesn't exist
    os.makedirs(tmp_folder)
    print(f"Folder created: {tmp_folder}")
else:
    # If the folder exists, pass
    print(f"Folder already exists: {tmp_folder}")

############# Data Loading #############

# Define file loading function
def load_documents_from_directory(corpus_file):    
    print("==== Loading documents from directory ====")
    num_lines = sum(1 for _ in open(corpus_file, "rb"))
    documents = []
    with open(corpus_file, encoding="utf8") as fIn:
        for line in tqdm(fIn, total=num_lines):
            parsed_line= json.loads(line)
            documents.append(parsed_line)
    return documents

## load sample data for testing

# Load documents
corpus_file = "data/Dragonball/data/dragonball_corpus_en_processed.jsonl"
documents = load_documents_from_directory(corpus_file)

# Load queries
query_file = "data/Dragonball/data/dragonball_queries_en_processed.jsonl"
queries = load_documents_from_directory(query_file)

# Save documents
pd.DataFrame(documents).to_csv(f"{tmp_folder}/documents.csv", index=False)
# Save queries
pd.DataFrame(queries).to_csv(f"{tmp_folder}/queries.csv", index=False)

############# Data Preprocessing #############

# Define chunking function
def create_chunks(documents, strategy: str = "fixed length", chunk_size: int = 100) -> pd.DataFrame:
    chunks: list[dict[str, Any]] = []
    # Right now the wikipedia text comes split already. Lets join it together and split the text into chunks ourselves.
    for document in documents:
        text = document["text"]
        title = document["doc_title"]
        all_chunk_texts: list[str] = []
        for char_span_start in range(0, len(text), chunk_size):
            chunk_text = text[char_span_start : char_span_start + chunk_size]  # noqa: E203
            all_chunk_texts.append(chunk_text)
        if strategy == "fixed length":
            for chunk_num, char_span_start in enumerate(range(0, len(text), chunk_size)):
                chunk_id = "{}_{}".format(document["doc_id"], chunk_num)
                chunks.append({
                    "chunk_id": chunk_id,
                    "doc_id": document["doc_id"],
                    "para_id": chunk_num,
                    "title": title,
                    "text": all_chunk_texts[chunk_num],
                    "meta_data": {
                        "start_offset": char_span_start,
                        "end_offset": min(len(text), char_span_start + chunk_size),
                    },
                })
        else:
            raise ValueError(f"Strategy {strategy} not implemented")

    return pd.DataFrame(chunks)

# Create chunks
chunks = create_chunks(documents, strategy="fixed length", chunk_size=100)

# Save chunks to file
chunks.to_csv(f"{tmp_folder}/chunks.csv", index=False)

############# Embedding #############
# load embedder
import torch
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from tqdm import tqdm
from transformers import AutoModel
from transformers import AutoTokenizer

def encode(text, batch_size, tokenizer, model, device) -> torch.Tensor:
    model.to(device)

    single_text = False
    if isinstance(text, str):
        text = [text]
        single_text = True

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    keys = list(inputs.keys())
    input_dataset = TensorDataset(*[inputs[k] for k in keys])
    num = list(inputs.values())[0].shape[0]
    all_embeddings = []
    with torch.no_grad():
        dataloader = DataLoader(input_dataset, batch_size=batch_size)
        for x in tqdm(dataloader, total=num // batch_size):
            dic = dict(zip(keys, x))
            outputs = model(**dic)
            embeddings = outputs[0][:, 0]
            all_embeddings.append(embeddings.detach().cpu())
    embeddings = torch.concatenate(all_embeddings, dim=0)

    if single_text:
        return embeddings[0]
    return embeddings

embedding_input_model = "Alibaba-NLP/gte-large-en-v1.5"
embedding_device = "cuda:0"
embedding_tokenizer = AutoTokenizer.from_pretrained(embedding_input_model, device_map=embedding_device)
embedding_model = AutoModel.from_pretrained(embedding_input_model, trust_remote_code=True, device_map=embedding_device)
embedding_batch_size = 100

chunks = pd.read_csv(f"{tmp_folder}/chunks.csv")
chunk_texts = chunks['text'].to_list()

# Generate chunk embeddings
chunk_embeddings = encode(chunk_texts, embedding_batch_size, embedding_tokenizer, embedding_model, embedding_device).numpy()

# Save embeddings to file
np.save(f"{tmp_folder}/chunk_embeddings.npy", chunk_embeddings)

query_texts = pd.DataFrame(queries)['input'].to_list()
query_embeddings = encode(query_texts, embedding_batch_size, embedding_tokenizer, embedding_model, embedding_device).numpy()

# Save embeddings to file
np.save(f"{tmp_folder}/query_embeddings.npy", query_embeddings)

############# Searching #############
# Method 1: load existing vector_db_client
from local_clients.vector_db_client import LocalNumpyVectorDBClient
vector_db_client = LocalNumpyVectorDBClient[str, dict[str, Any]]()

ids = chunks["chunk_id"]
topk = 5

vector_db_client.add(vectors=chunk_embeddings, ids=ids, payloads=chunks.to_dict(orient="records"))
ids, retrieved_chunks, distances = vector_db_client.search(query_embeddings, topk)

# Method 2: Define new search method (to-do)

# Save retrieved chunks to file
np.save(f"{tmp_folder}/retrieved_chunks.npy", retrieved_chunks)

############# Reranking #############
# Method 1: load existing rerank_client
from local_clients.rerank_client.local_rerank_client import LocalRerankClient
from omegaconf import OmegaConf

config = OmegaConf.load("local_clients/config.yaml")
rerank_client = LocalRerankClient(config.rag.rerank)

query_inputs = pd.read_csv(f'{tmp_folder}/queries.csv')['input']
retrieved_chunks = np.load(f"{tmp_folder}/retrieved_chunks.npy", allow_pickle=True)
rerank_batch_size = 5
rerank_num_passes = 1
rerank_window_size = 1000
rerank_step = 1000

# Generate rerank order
rerank_order = rerank_client.rerank_batch(
    queries=query_inputs,
    chunks=[[c["text"] for c in retrieved_chunk] for retrieved_chunk in retrieved_chunks],
    batch_size=rerank_batch_size,
    num_passes=rerank_num_passes,
    window_size=rerank_window_size,
    step=rerank_step)

# Save rerank order to file
np.save(f"{tmp_folder}/rerank_order.npy", rerank_order)

############# Generation #############
# Method 1: load existing generate_client
from local_clients.generate_client.local_generate_client import LocalGenerateClient
from omegaconf import OmegaConf

config = OmegaConf.load("local_clients/config.yaml")
generate_client = LocalGenerateClient(config.rag.generator)

retrieved_chunks = np.load(f"{tmp_folder}/retrieved_chunks.npy",allow_pickle=True)
rerank_order = np.load(f"{tmp_folder}/rerank_order.npy")
query_inputs = pd.read_csv(f"{tmp_folder}/queries.csv")["input"]

num_rerank_chunks = 3
rerank_context = np.take_along_axis(retrieved_chunks, rerank_order[:, : num_rerank_chunks], axis=1)
generator_batch_size = 1
return_logits = True

generated_text, generated_logits = generate_client.generate_batch(
    query_inputs,
    rerank_context,
    batch_size=generator_batch_size,
    return_logits=return_logits,
)
generated_text = pd.DataFrame(generated_text, columns=["generated_text"])

# Save generated text to file
generated_text.to_csv(f"{tmp_folder}/generated_text.csv", index=False)
np.save(f"{tmp_folder}/generated_logits.npy", generated_logits)

############# Evaluation #############
from eval_metrics.all_eval_metrics import *

query_info = pd.read_csv(f"{tmp_folder}/queries.csv")
query_info = preprocess_query_info(query_info)

generated_text = pd.read_csv(f"{tmp_folder}/generated_text.csv")
generated_text = preprocess_generated_text(generated_text)
generated_text["id"] = query_info["id"].astype(str)

chunk_info = pd.read_csv(f"{tmp_folder}/chunks.csv")

# Load retrieved chunks and rerank order
retrieved_chunks = np.load(f"{tmp_folder}/retrieved_chunks.npy", allow_pickle=True)
rerank_order = np.load(f"{tmp_folder}/rerank_order.npy")

# Updated metrics list with new ones
metrics = ['squad', 'rouge', 'retrieval', 'bleu', 'bert_score']

# Gather requested results
results = {}
for eval_metric_name in metrics:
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
        
# Save results to file
np.save(f"{tmp_folder}/results.npy", results)

print("All done! Evalution results: ", results)

with mlflow.start_run(run_name=run_name) as run:
    # Log the error metrics that were calculated during validation
    for metric_name, metric_value in results.items():
        metric_value['run_name'] = run_name
        mlflow.log_dict(metric_value, f"{metric_name}.json")

