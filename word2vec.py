import numpy as np

def sigmoid(x):
    """
    Numerically stable sigmoid function.
    np.clip prevents overflow errors if dot products get too large or small.
    """
    x = np.clip(x, -10, 10)
    return 1 / (1 + np.exp(-x))

class SGNS:
    def __init__(self, vocab_size, embedding_dim):
        """
        Initializes the two weight matrices.
        vocab_size: Number of unique words (e.g., 8778)
        embedding_dim: Size of the dense vectors (e.g., 50 or 100)
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # W_in: Center word embeddings
        # W_out: Context/Negative word embeddings
        # We initialize with small random values (mean 0, std 0.01)
        self.W_in = np.random.randn(vocab_size, embedding_dim) * 0.01
        self.W_out = np.random.randn(vocab_size, embedding_dim) * 0.01

    def forward_backward_update(self, center_idx, context_idx, negative_indices, lr):
        """
        Executes one step of optimization: Forward pass, Loss calculation, 
        Gradient calculation, and Parameter updates.
        lr: Learning rate (alpha)
        """
        # --------------------------------------------------------
        # Fetch the specific vectors we need (Sparse lookup)
        # --------------------------------------------------------
        v_c = self.W_in[center_idx]             # Shape: (D,)
        u_o = self.W_out[context_idx]           # Shape: (D,)
        u_k = self.W_out[negative_indices]      # Shape: (K, D) where K is num negative samples

        # --------------------------------------------------------
        # Forward Pass (Compute scores and probabilities)
        # --------------------------------------------------------
        # Score for true context word
        z_o = np.dot(u_o, v_c)
        p_o = sigmoid(z_o)
        
        # Scores for negative words
        z_k = np.dot(u_k, v_c)
        p_k = sigmoid(z_k)

        # --------------------------------------------------------
        # Compute Loss (Binary Cross-Entropy)
        # Note: We compute it for tracking, but the gradients don't strictly need it
        # --------------------------------------------------------
        # To avoid log(0), we add a tiny epsilon
        eps = 1e-10
        loss = -np.log(p_o + eps) - np.sum(np.log(1 - p_k + eps))

        # --------------------------------------------------------
        # Backward Pass (Compute Gradients)
        # --------------------------------------------------------
        # Derivative of loss w.r.t true context dot product (p - target) -> (p_o - 1)
        dz_o = p_o - 1.0  
        
        # Derivative of loss w.r.t negative context dot products -> (p_k - 0)
        dz_k = p_k        
        
        # Gradients for the vectors (Chain Rule)
        grad_u_o = dz_o * v_c                     # Shape: (D,)
        grad_u_k = np.outer(dz_k, v_c)            # Shape: (K, D)
        
        # Gradient for center vector depends on BOTH true and negative context gradients
        grad_v_c = dz_o * u_o + np.dot(dz_k, u_k) # Shape: (D,)

        # --------------------------------------------------------
        # Parameter Updates (Stochastic Gradient Descent)
        # --------------------------------------------------------
        self.W_out[context_idx] -= lr * grad_u_o
        self.W_out[negative_indices] -= lr * grad_u_k
        self.W_in[center_idx] -= lr * grad_v_c
        
        return loss

# =====================================================================
# IMMEDIATE TESTING BLOCK
# =====================================================================
if __name__ == "__main__":
    print("--- Testing word2vec.py (SGNS Core Logic) ---")
    
    # Fake vocabulary of 100 words, embedding dimension of 50
    vocab_size = 100
    embedding_dim = 50
    model = SGNS(vocab_size, embedding_dim)
    
    print(f"Initialized W_in shape: {model.W_in.shape}")
    print(f"Initialized W_out shape: {model.W_out.shape}")
    
    # Simulate a single training step
    center_idx = 10
    context_idx = 42
    # Simulate 5 negative samples
    negative_indices = np.array([5, 12, 88, 34, 91]) 
    learning_rate = 0.05
    
    # Run the update multiple times to ensure loss goes down
    print("\nSimulating training on a single word pair to check if loss decreases...")
    for i in range(5):
        loss = model.forward_backward_update(center_idx, context_idx, negative_indices, learning_rate)
        print(f"Step {i+1}, Loss: {loss:.6f}")