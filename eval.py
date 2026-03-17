import numpy as np
import json

def load_model(model_dir="models"):
    """Loads the vocabulary and the trained numpy embeddings."""
    with open(f"{model_dir}/word2id.json", "r") as f:
        word2id = json.load(f)
    
    # JSON keys are always strings, so we need to convert the ID back to an integer
    id2word = {int(idx): word for word, idx in word2id.items()}
    
    embeddings = np.load(f"{model_dir}/embeddings.npy")
    
    return embeddings, word2id, id2word

def get_most_similar(query_word, embeddings, word2id, id2word, top_k=5):
    """
    Computes cosine similarity between the query word and all other words,
    returning the top_k most similar words.
    """
    if query_word not in word2id:
        return f"Word '{query_word}' not in vocabulary."
    
    query_idx = word2id[query_word]
    query_vec = embeddings[query_idx]
    
    # Compute dot product of query_vec with all embeddings
    dot_products = np.dot(embeddings, query_vec)
    
    # Compute norms (magnitudes) of the vectors
    query_norm = np.linalg.norm(query_vec)
    all_norms = np.linalg.norm(embeddings, axis=1)
    
    # Calculate Cosine Similarity: (A dot B) / (||A|| * ||B||)
    # Add a tiny epsilon to avoid division by zero
    similarities = dot_products / (query_norm * all_norms + 1e-10)
    
    # Get the indices of the highest scores
    # np.argsort sorts ascending, so we grab the end of the array and reverse it [::-1]
    top_indices = np.argsort(similarities)[-(top_k+1):][::-1]
    
    results = []
    for idx in top_indices:
        if idx != query_idx: # Skip the query word itself (similarity would be 1.0)
            results.append((id2word[idx], similarities[idx]))
            if len(results) == top_k:
                break
                
    return results

if __name__ == "__main__":
    print("--- Testing eval.py ---")
    try:
        embeddings, word2id, id2word = load_model()
        print(f"Model loaded successfully! Vocabulary size: {len(word2id)}")
        
        # Test a few concepts. 
        # Note: Because we trained on a small 500k word slice for just 1 epoch, 
        # the semantics won't be perfect, but we should be able to see strong syntactic groupings
        test_words = ["one", "first", "american", "war", "state"]
        
        for word in test_words:
            print(f"\nMost similar to '{word}':")
            results = get_most_similar(word, embeddings, word2id, id2word, top_k=5)
            
            if isinstance(results, str):
                print(results)
            else:
                for sim_word, score in results:
                    print(f"  - {sim_word} (score: {score:.4f})")
                    
    except FileNotFoundError:
        print("Model files not found. Please run train.py first.")