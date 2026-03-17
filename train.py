import numpy as np
import time
import json
import os

# Import custom modules
from data_loader import download_text8, load_words, build_vocab, generate_training_data, get_negative_sampling_probabilities
from word2vec import SGNS

def train():
    # =====================================================================
    # Hyperparameters
    # =====================================================================
    # For local testing keep MAX_WORDS small to avoid waiting hours.
    #! Increase this for the final submission.
    MAX_WORDS = 500000     
    WINDOW_SIZE = 2
    MIN_FREQ = 5
    EMBEDDING_DIM = 50
    NUM_NEGATIVES = 5      # Number of negative samples per true pair
    LEARNING_RATE = 0.05
    EPOCHS = 1             # 1 epoch is plenty for a pure NumPy implementation on CPU

    print("=== Starting Word2Vec (SGNS) Training Pipeline ===")

    # =====================================================================
    # Data Preparation
    # =====================================================================
    filepath = download_text8()
    words = load_words(filepath, max_words=MAX_WORDS)
    word2id, id2word, vocab_counts = build_vocab(words, min_freq=MIN_FREQ)
    
    vocab_size = len(word2id)
    print(f"Final Vocabulary Size: {vocab_size}")

    training_pairs = generate_training_data(words, word2id, window_size=WINDOW_SIZE)
    neg_probs = get_negative_sampling_probabilities(vocab_counts, word2id)

    # =====================================================================
    # Model Initialization
    # =====================================================================
    print(f"\nInitializing SGNS model (Vocab: {vocab_size}, Dim: {EMBEDDING_DIM})...")
    model = SGNS(vocab_size, embedding_dim=EMBEDDING_DIM)

    # =====================================================================
    # The Core Training Loop
    # =====================================================================
    print("\nBeginning training...")
    total_pairs = len(training_pairs)
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        epoch_loss = 0
        
        # Shuffle training data at the start of each epoch
        np.random.shuffle(training_pairs)
        
        for step, (center_idx, context_idx) in enumerate(training_pairs):
            
            # Sample K negative words based on our adjusted probabilities
            # Note: We don't strictly prevent the true context word from being sampled as a negative, 
            # because in a vocab of 8000+, the collision chance is tiny and checking for it slows down NumPy.
            negative_indices = np.random.choice(
                vocab_size, 
                size=NUM_NEGATIVES, 
                p=neg_probs, 
                replace=True
            )
            
            # Perform one step of backpropagation
            loss = model.forward_backward_update(
                center_idx, 
                context_idx, 
                negative_indices, 
                LEARNING_RATE
            )
            
            epoch_loss += loss
            
            # Print progress every 100,000 steps so we know it hasn't frozen
            if (step + 1) % 100000 == 0:
                elapsed = time.time() - start_time
                avg_loss = epoch_loss / (step + 1)
                print(f"Epoch {epoch+1} | Step {step+1}/{total_pairs} | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")
                
    print("\nTraining Complete!")
    print(f"Total training time: {(time.time() - start_time) / 60:.2f} minutes")

    # =====================================================================
    # Save the Artifacts
    # =====================================================================
    print("\nSaving word embeddings and vocabulary...")
    os.makedirs("models", exist_ok=True)
    
    # Save the input weight matrix (these are our actual word embeddings)
    np.save("models/embeddings.npy", model.W_in)
    
    # Save the dictionary mapping so we know which row corresponds to which word
    with open("models/word2id.json", "w") as f:
        json.dump(word2id, f)
        
    print("Saved successfully to the 'models/' directory.")

if __name__ == "__main__":
    train()