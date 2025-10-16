import boto3
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer
from typing import List
from tenacity import retry, stop_after_attempt, wait_exponential
from config import AWS_REGION, EMBEDDING_MODEL_ID, MODE, LOCAL_EMBEDDING_MODEL, LOCAL_EMBEDDING_DEVICE, EMBEDDING_BATCH_SIZE, TMP_FOLDER

bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name=AWS_REGION
)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    reraise=True
)
def invoke_bedrock_with_retry(text: str):
    body = json.dumps({"inputText": text})
    return bedrock.invoke_model(
        modelId=EMBEDDING_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json"
    )

def encode_local(text, batch_size, device=LOCAL_EMBEDDING_DEVICE) -> np.ndarray:
    """Local embedding generation using transformers"""
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_EMBEDDING_MODEL, device_map=device)
    model = AutoModel.from_pretrained(LOCAL_EMBEDDING_MODEL, trust_remote_code=True, device_map=device)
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
        return embeddings[0].numpy()
    return embeddings.numpy()

def encode_bedrock(texts: List[str], batch_size: int = 10) -> np.ndarray:
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for text in batch:
            try:
                response = invoke_bedrock_with_retry(text)
                response_body = json.loads(response['body'].read().decode('utf-8'))
                embedding = np.array(response_body['embedding'])
                embeddings.append(embedding)
                time.sleep(0.5)
            except Exception as e:
                print(f"Error generating embedding for text: {e}")
                embeddings.append(np.zeros(1536))
                time.sleep(1)
    return np.stack(embeddings)

def get_embeddings(texts: List[str], batch_size: int = 100) -> np.ndarray:
    """Get embeddings using selected method"""
    if MODE["embedding"] == "local":
        return encode_local(texts, batch_size)
    elif MODE["embedding"] == "bedrock":
        return encode_bedrock(texts, batch_size)
    else:
        raise ValueError(f"Unknown embedding mode: {MODE['embedding']}") 

def generate_embeddings(chunks, queries):
    # Generate embeddings
    chunk_texts = chunks['text'].to_list()
    chunk_embeddings = get_embeddings(chunk_texts, EMBEDDING_BATCH_SIZE)
    np.save(f"{TMP_FOLDER}/chunk_embeddings.npy", chunk_embeddings)
    
    query_texts = pd.DataFrame(queries)['input'].to_list()
    query_embeddings = get_embeddings(query_texts, EMBEDDING_BATCH_SIZE)
    np.save(f"{TMP_FOLDER}/query_embeddings.npy", query_embeddings)
    
    return chunk_embeddings, query_embeddings