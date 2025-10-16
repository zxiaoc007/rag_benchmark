# rag_benchmark
A flexible and interactive rag pipeline where researchers can explore and try different methods, and display benchmarking evaluation with a UI.

## Environment
You can use conda for environment setup:
```sh
conda create --name rag --file requirements.txt
conda activate rag
```

## Repository Structure
The repository is organized into the following modules:

- `modules/`: Core RAG pipeline components
  - `embedding.py`: Handles document and query embeddings
  - `retrieval.py`: Implements search functionality
  - `reranking.py`: Reranks retrieved documents
  - `generation.py`: Generates responses
  - `evaluation.py`: Evaluates pipeline performance
- `utils/`: Utility functions and helpers
- `local_clients/`: Local implementations of various services
- `data/`: Data storage directory
- `leaderboard-webpage/`: Frontend for displaying experiment results

## Running the Pipeline
The main pipeline can be run using `main.py`. The pipeline uses the `PipelineStep` enum to control which steps to run:

```python
from main import PipelineStep, run_pipeline

# Run full pipeline
run_pipeline()

# Or run from a specific step
run_pipeline(start_step=PipelineStep.SEARCH)

# Or run between specific steps
run_pipeline(
    start_step=PipelineStep.SEARCH,
    end_step=PipelineStep.GENERATE
)
```

The available pipeline steps are:
1. `PipelineStep.DATA_LOADING` - Load and process data
2. `PipelineStep.EMBEDDING` - Generate embeddings
3. `PipelineStep.SEARCH` - Search for relevant chunks
4. `PipelineStep.RERANK` - Rerank retrieved chunks
5. `PipelineStep.GENERATE` - Generate responses
6. `PipelineStep.EVALUATE` - Evaluate results

For each run, the results are saved at `mlruns` and the performance metrics are saved at `mlartifacts/`. The run experiment can be viewed at `http://127.0.0.1:8088/#/experiments/0/runs/<run_id>`

## all_in_one_notebook

This is an all-in-one RAG (Retrieval-Augmented Generation) notebook. 

It contains the following components:

1. [Data Loading](#Data-Loading) Load your data from various sources.
2. [Chunking](#Chunking) Split the data into chunks.
3. [Embedding](#Embedding) Generate embeddings for chunks and queries.
4. [Searching](#Searching) Search for relevant chunks.
5. [Ranking](#Ranking) Rank the retrieved chunks.
6. [Generating](#Generating) Generate responses or outputs.
7. [Evaluation](#Evaluation) Evaluate the performance of the RAG system.

For each of these sections, you can either load an existing client or define your own function. 

The input and output of each component are specified to ensure smooth integration and functionality.

## all_in_one_script
This is an all-in-one script that runs all the rag components and use mlflow to track the experiments.

To run the script:
```sh
python all_in_one_script.py
```

For each run, the run is saved at `mlruns` and the performance metrics are saved at `mlartifacts/`. The run experiment can be seen at `http://127.0.0.1:8088/#/experiments/0/runs/<run_id>`

## leaderboard-webpage
A frontend that displays all the experiement runs and performance metrics in one leaderboard.