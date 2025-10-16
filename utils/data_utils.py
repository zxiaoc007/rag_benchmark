import json
import pandas as pd
from tqdm.autonotebook import tqdm
from typing import List, Dict, Any

def load_documents_from_directory(corpus_file: str) -> List[Dict]:
    print("==== Loading documents from directory ====")
    num_lines = sum(1 for _ in open(corpus_file, "rb"))
    documents = []
    with open(corpus_file, encoding="utf8") as fIn:
        for line in tqdm(fIn, total=num_lines):
            parsed_line = json.loads(line)
            documents.append(parsed_line)
    return documents

def create_chunks(documents: List[Dict], strategy: str = "fixed length", chunk_size: int = 100) -> pd.DataFrame:
    chunks: List[Dict[str, Any]] = []
    for document in documents:
        text = document["text"]
        title = document["doc_title"]
        all_chunk_texts: List[str] = []
        for char_span_start in range(0, len(text), chunk_size):
            chunk_text = text[char_span_start : char_span_start + chunk_size]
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