import os
import urllib.request
import zipfile
from collections import Counter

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

# =====================================================================
# IMMEDIATE TESTING BLOCK
# =====================================================================
if __name__ == "__main__":
    print("--- Testing data_loader.py ---")
    
    # 1. Test Download
    filepath = download_text8()
    
    # 2. Test Loading (Limit to 500,000 words for testing so it's fast)
    # The full text8 has about 17 million words!
    words = load_words(filepath, max_words=500000)
    print(f"First 10 words: {words[:10]}")
    print(f"Total words loaded: {len(words)}")
    
    # 3. Test Vocabulary Building
    word2id, id2word, vocab_counts = build_vocab(words, min_freq=5)
    
    # 4. Verify some basic mappings
    sample_word = "the"
    if sample_word in word2id:
        sample_id = word2id[sample_word]
        print(f"Index of '{sample_word}': {sample_id}")
        print(f"Word at index {sample_id}: {id2word[sample_id]}")
        print(f"Frequency of '{sample_word}': {vocab_counts[sample_word]}")
    else:
        print(f"'{sample_word}' got filtered out!")