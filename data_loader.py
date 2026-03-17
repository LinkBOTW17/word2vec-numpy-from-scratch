import os
import urllib.request
import zipfile
from collections import Counter
import numpy as np 

def download_text8(save_dir="data"):
    """
    Downloads and extracts the text8 dataset if it doesn't already exist locally.
    """
    os.makedirs(save_dir, exist_ok=True)
    zip_path = os.path.join(save_dir, "text8.zip")
    extract_path = os.path.join(save_dir, "text8")

    if not os.path.exists(extract_path):
        print("Downloading text8 dataset (this might take a minute)...")
        url = "http://mattmahoney.net/dc/text8.zip"
        urllib.request.urlretrieve(url, zip_path)
        
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(save_dir)
        print("Extraction complete.")
    else:
        print("Dataset already exists locally.")
        
    return extract_path

def load_words(filepath, max_words=None):
    """
    Reads the text file and splits it into a list of words.
    We use max_words to slice the dataset so we can train quickly during development.
    """
    print("Loading words into memory...")
    with open(filepath, 'r') as f:
        text = f.read()
        # text8 is already lowercase with no punctuation, so we just split by spaces
        words = text.split()
    
    if max_words:
        words = words[:max_words]
    
    return words

def build_vocab(words, min_freq=5):
    """
    Builds the vocabulary mappings.
    min_freq: Words appearing less than this are discarded to reduce matrix size and noise.
    """
    print(f"Building vocabulary (min_freq={min_freq})...")
    word_counts = Counter(words)
    
    # Keep only words that appear at least `min_freq` times
    filtered_words = [w for w, count in word_counts.items() if count >= min_freq]
    
    # Create the dictionaries for converting words to matrix indices and vice versa
    word2id = {w: i for i, w in enumerate(filtered_words)}
    id2word = {i: w for i, w in enumerate(filtered_words)}
    
    # We will need the frequencies of these specific words later for Negative Sampling
    vocab_counts = {w: word_counts[w] for w in filtered_words}
    
    print(f"Original vocabulary size: {len(word_counts)}")
    print(f"Filtered vocabulary size: {len(word2id)}")
    
    return word2id, id2word, vocab_counts


def generate_training_data(words, word2id, window_size=2):
    """
    Slides a window across the text to generate (center_word, context_word) integer pairs.
    """
    print(f"Generating training pairs (window_size={window_size})...")
    
    # First, convert all words to their integer IDs. Skip words not in our vocab.
    word_indices = [word2id[w] for w in words if w in word2id]
    
    training_data = []
    
    for i in range(len(word_indices)):
        center_word = word_indices[i]
        
        # Determine the sliding window boundaries (handle edges of the text)
        start = max(0, i - window_size)
        end = min(len(word_indices), i + window_size + 1)
        
        for j in range(start, end):
            if i != j: # Don't pair the center word with itself
                context_word = word_indices[j]
                training_data.append((center_word, context_word))
                
    print(f"Total training pairs generated: {len(training_data)}")
    return training_data

def get_negative_sampling_probabilities(vocab_counts, word2id, power=0.75):
    """
    Implements the Unigram distribution raised to the 3/4 power.
    This is a critical optimization from the original Word2Vec paper.
    """
    print("Calculating negative sampling probabilities...")
    vocab_size = len(word2id)
    probabilities = np.zeros(vocab_size)
    
    # Fill the array with raw counts
    for word, count in vocab_counts.items():
        word_idx = word2id[word]
        probabilities[word_idx] = count
        
    # Raise to the power of 0.75
    probabilities = np.power(probabilities, power)
    
    # Normalize so they sum to 1.0 (making it a valid probability distribution)
    probabilities = probabilities / np.sum(probabilities)
    
    return probabilities

# =====================================================================
# IMMEDIATE TESTING BLOCK
# =====================================================================
if __name__ == "__main__":
    print("--- Testing data_loader.py ---")
    
    # Test Download
    filepath = download_text8()
    
    # Test Loading (Limit to 500,000 words for testing so it's fast)
    words = load_words(filepath, max_words=500000)
    print(f"First 10 words: {words[:10]}")
    print(f"Total words loaded: {len(words)}")
    
    # Test Vocabulary Building
    word2id, id2word, vocab_counts = build_vocab(words, min_freq=5)
    
    # Verify some basic mappings
    sample_word = "the"
    if sample_word in word2id:
        sample_id = word2id[sample_word]
        print(f"Index of '{sample_word}': {sample_id}")
        print(f"Word at index {sample_id}: {id2word[sample_id]}")
        print(f"Frequency of '{sample_word}': {vocab_counts[sample_word]}")
    else:
        print(f"'{sample_word}' got filtered out!")
        
    # Test Training Data Generation
    training_data = generate_training_data(words, word2id, window_size=2)
    
    # Let's see the first 4 pairs to verify our sliding window works
    print("\nFirst 4 training pairs (Center, Context):")
    for center_id, context_id in training_data[:4]:
        print(f"({id2word[center_id]}, {id2word[context_id]})")
        
    # Generate Negative Sampling Probabilities
    neg_probs = get_negative_sampling_probabilities(vocab_counts, word2id)
    print(f"\nProbability distribution array shape: {neg_probs.shape}")
    print(f"Sum of probabilities (should be exactly 1.0): {np.sum(neg_probs)}")