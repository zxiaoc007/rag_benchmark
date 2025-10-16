from flask import Flask, jsonify, send_from_directory
import os
import json

app = Flask(__name__)

# Get the absolute path to the current directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Base directory for experiments
ARTIFACTS_DIR = "/home/lisa/rag_benchmark/mlartifacts/0"

@app.route('/')
def index():
    print(f"Serving index.html from {CURRENT_DIR}")
    return send_from_directory(CURRENT_DIR, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    print(f"Serving static file: {path}")
    return send_from_directory(CURRENT_DIR, path)

@app.route('/list-experiments')
def list_experiments():
    print(f"Listing experiments from: {ARTIFACTS_DIR}")
    experiments = []
    try:
        if not os.path.exists(ARTIFACTS_DIR):
            print(f"Warning: Artifacts directory does not exist: {ARTIFACTS_DIR}")
            return jsonify([])
            
        experiments = [d for d in os.listdir(ARTIFACTS_DIR) 
                      if os.path.isdir(os.path.join(ARTIFACTS_DIR, d))]
        print(f"Found experiments: {experiments}")
    except Exception as e:
        print(f"Error listing experiments: {e}")
        return jsonify({"error": str(e)}), 500
    return jsonify(experiments)

@app.route('/mlartifacts/0/<experiment>/artifacts/<filename>')
def serve_experiment_artifacts(experiment, filename):
    file_path = os.path.join(ARTIFACTS_DIR, experiment, 'artifacts', filename)
    print(f"Attempting to serve artifact: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return jsonify({"error": "File not found"}), 404
        
    try:
        # Verify the JSON can be loaded
        with open(file_path, 'r') as f:
            data = json.load(f)
        print(f"Successfully loaded JSON from {file_path}")
        return jsonify(data)
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print(f"Server starting...")
    print(f"Current directory: {CURRENT_DIR}")
    print(f"Artifacts directory: {ARTIFACTS_DIR}")
    print(f"Server will be available at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)