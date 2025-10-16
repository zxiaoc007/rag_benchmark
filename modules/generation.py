import boto3
import json
import numpy as np
from typing import List, Dict, Tuple
from tenacity import retry, stop_after_attempt, wait_exponential
from config import AWS_REGION, GENERATION_MODEL_ID, MODE
from local_clients.generate_client.local_generate_client import LocalGenerateClient
from omegaconf import OmegaConf
from dotenv import load_dotenv
import time
from tqdm.autonotebook import tqdm

load_dotenv()

bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name=AWS_REGION
)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    reraise=True
)
def generate_single(query: str, context: List[Dict]) -> Tuple[str, float]:
    """
    Generate a single response using Bedrock's LLM
    """
    context_text = " ".join([chunk['text'] for chunk in context])
    
    prompt = f"""
    Context: {context_text}
    
    Question: {query}
    
    Provide a concise answer based on the context above.
    Answer:
    """
    
    body = json.dumps({
        "prompt": prompt,
        "max_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.9
    })
    
    response = bedrock.invoke_model(
        modelId=GENERATION_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json"
    )
    
    response_body = json.loads(response['body'].read().decode('utf-8'))
    generated_text = response_body['completion'].strip()
    logit_score = response_body.get('logprobs', {}).get('token_logprobs', [0])[0]
    
    return generated_text, logit_score

def generate_bedrock(queries: List[str], contexts: List[List[Dict]], batch_size: int = 1) -> Tuple[List[str], np.ndarray]:
    """Bedrock generation using Llama 3 model"""
    generated_texts = []
    generated_logits = []
    
    for query, context in tqdm(zip(queries, contexts), total=len(queries), desc="Generating responses"):
        try:
            # Prepare context by joining relevant chunks
            context_text = " ".join([chunk['text'] for chunk in context])
            
            # Llama 3 specific prompt format
            prompt = f"""[INST] Using the following context, answer the question.

Context: {context_text}

Question: {query}

Answer: [/INST]"""
            
            # Correct format for Llama 3 in Bedrock
            body = json.dumps({
                "prompt": prompt,
                "temperature": 0.7,
                "top_p": 0.9,
                "max_gen_len": 512
            })
            
            response = bedrock.invoke_model(
                modelId=GENERATION_MODEL_ID,
                body=body,
                contentType="application/json",
                accept="application/json"
            )
            
            response_body = json.loads(response['body'].read().decode('utf-8'))
            
            # Extract generated text from Llama 3's response
            generated_text = response_body.get('generation', '').strip()
            logit_score = 0.0  # Placeholder as Llama 3 might not provide logits
            
            generated_texts.append(generated_text)
            generated_logits.append(logit_score)
            
            # Add delay between requests to avoid rate limiting
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error in generation: {e}")
            print(f"Full error details: {str(e)}")
            print(f"Request body: {body}")
            if 'response_body' in locals():
                print(f"Response body: {response_body}")
            generated_texts.append("")
            generated_logits.append(0.0)
    
    return generated_texts, np.array(generated_logits)

def generate_local(queries: List[str], contexts: List[List[Dict]], batch_size: int = 1) -> Tuple[List[str], np.ndarray]:
    """Local generation using existing client"""
    config = OmegaConf.load("local_clients/config.yaml")
    generate_client = LocalGenerateClient(config.rag.generator)
    
    return generate_client.generate_batch(
        queries,
        contexts,
        batch_size=batch_size,
        return_logits=True
    )

def generate(queries: List[str], contexts: List[List[Dict]], batch_size: int = 1) -> Tuple[List[str], np.ndarray]:
    """Generate using selected method"""
    if MODE["generate"] == "local":
        return generate_local(queries, contexts, batch_size)
    elif MODE["generate"] == "bedrock":
        return generate_bedrock(queries, contexts, batch_size)
    else:
        raise ValueError(f"Unknown generate mode: {MODE['generate']}") 