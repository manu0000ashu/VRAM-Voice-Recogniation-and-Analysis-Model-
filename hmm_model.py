import numpy as np

class HMM:
    def __init__(self, n_states, n_observations):
        """
        Initialize HMM model
        
        Args:
            n_states (int): Number of hidden states
            n_observations (int): Number of possible observations
        """
        self.n_states = n_states
        self.n_observations = n_observations
        
        # Initialize model parameters
        # A: state transition probabilities
        # B: observation emission probabilities
        # pi: initial state distribution
        self.A = np.ones((n_states, n_states)) / n_states  # Uniform initialization
        self.B = np.ones((n_states, n_observations)) / n_observations  # Uniform initialization
        self.pi = np.ones(n_states) / n_states  # Uniform initialization
        
    def forward(self, observations):
        """Forward algorithm (scaled version for numerical stability)"""
        T = len(observations)
        alpha = np.zeros((T, self.n_states))
        c = np.zeros(T)  # Scaling factors
        
        # Initialize alpha
        alpha[0] = self.pi * self.B[:, observations[0]]
        c[0] = 1.0 / (alpha[0].sum() + 1e-10)  # Add small constant to avoid division by zero
        alpha[0] = alpha[0] * c[0]
        
        # Recursion
        for t in range(1, T):
            for j in range(self.n_states):
                alpha[t, j] = np.sum(alpha[t-1] * self.A[:, j]) * self.B[j, observations[t]]
            c[t] = 1.0 / (alpha[t].sum() + 1e-10)  # Add small constant
            alpha[t] = alpha[t] * c[t]
            
        return alpha, c


    def backward(self, observations, c):
        """Backward algorithm (scaled version)"""
        T = len(observations)
        beta = np.zeros((T, self.n_states))
        
        # Initialize beta
        beta[-1] = c[-1]  # Scale factor
        
        # Backward recursion
        for t in range(T-2, -1, -1):
            for i in range(self.n_states):
                beta[t, i] = np.sum(self.A[i, :] * self.B[:, observations[t+1]] * beta[t+1, :])
            beta[t] = c[t] * beta[t]  # Scale beta
            
        return beta
    
    def compute_gamma(self, alpha, beta):
        """Compute gamma values"""
        return alpha * beta / np.sum(alpha * beta, axis=1)[:, np.newaxis]
    
    def compute_xi(self, observations, alpha, beta, c):
        """Compute xi values"""
        T = len(observations)
        xi = np.zeros((T-1, self.n_states, self.n_states))
        
        for t in range(T-1):
            for i in range(self.n_states):
                for j in range(self.n_states):
                    xi[t, i, j] = alpha[t, i] * self.A[i, j] * self.B[j, observations[t+1]] * beta[t+1, j]
            xi[t] /= np.sum(xi[t])  # Normalize xi
        
        return xi
    
    def train(self, observations_list, max_iter=50, tol=1e-4):
        """
        Train the HMM using the Baum-Welch algorithm
        
        Args:
            observations_list: List of observation sequences
            max_iter: Maximum number of iterations
            tol: Convergence threshold
        """
        # Ensure all observations are within valid range
        for i, obs_seq in enumerate(observations_list):
            observations_list[i] = np.clip(obs_seq, 0, self.n_observations - 1).astype(int)
        
        prev_log_prob = -float('inf')
        
        for iteration in range(max_iter):
            # Initialize accumulators
            A_num = np.zeros_like(self.A)
            B_num = np.zeros_like(self.B)
            pi_num = np.zeros_like(self.pi)
            A_den = np.zeros(self.n_states)
            B_den = np.zeros(self.n_states)
            
            log_prob = 0
            
            for observations in observations_list:
                T = len(observations)
                
                # Skip empty sequences
                if T == 0:
                    continue
                    
                # Forward pass
                alpha, c = self.forward(observations)
                
                # Backward pass
                beta = self.backward(observations, c)
                
                # Update log probability
                log_prob += -np.sum(np.log(c))
                
                # Compute gamma and xi
                gamma = self.compute_gamma(alpha, beta)
                xi = self.compute_xi(observations, alpha, beta, c)
                
                # Update accumulators
                pi_num += gamma[0]
                A_num += np.sum(xi, axis=0)
                A_den += np.sum(gamma[:-1], axis=0)
                
                # Update B numerator - handle out-of-bounds observations
                for t in range(T):
                    obs = min(observations[t], self.n_observations - 1)
                    B_num[:, obs] += gamma[t]
                
                B_den += np.sum(gamma, axis=0)
            
            # Avoid division by zero
            A_den[A_den == 0] = 1e-10
            B_den[B_den == 0] = 1e-10
            
            # Update model parameters
            self.pi = pi_num / len(observations_list)
            self.A = A_num / A_den[:, np.newaxis]
            self.B = B_num / B_den[:, np.newaxis]
            
            # Check for convergence
            if iteration > 0 and abs(log_prob - prev_log_prob) < tol:
                print(f"Converged after {iteration + 1} iterations")
                break
                
            prev_log_prob = log_prob
            print(f"Iteration {iteration + 1}, Log Likelihood: {log_prob}")
        else:
            print(f"Reached maximum number of iterations ({max_iter})")
            
        return log_prob
    
    def save(self, filepath):
        """
        Save the HMM model to a file
        
        Args:
            filepath: Path to save the model
        """
        import pickle
        with open(filepath, 'wb') as f:
            model_data = {
                'n_states': self.n_states,
                'n_observations': self.n_observations,
                'A': self.A,
                'B': self.B,
                'pi': self.pi
            }
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """
        Load an HMM model from a file
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            HMM: Loaded HMM model
        """
        import pickle
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        # Create a new HMM instance
        hmm = cls(model_data['n_states'], model_data['n_observations'])
        
        # Set the model parameters
        hmm.A = model_data['A']
        hmm.B = model_data['B']
        hmm.pi = model_data['pi']
        
        print(f"Model loaded from {filepath}")
        return hmm
    
    def predict(self, observations):
        """Predict the most likely state sequence using Viterbi algorithm"""
        T = len(observations)
        
        # Initialize delta and psi
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)
        
        # Initialization
        delta[0] = self.pi * self.B[:, observations[0]]
        
        # Recursion
        for t in range(1, T):
            for j in range(self.n_states):
                prob = delta[t-1] * self.A[:, j]
                psi[t, j] = np.argmax(prob)
                delta[t, j] = np.max(prob) * self.B[j, observations[t]]
        
        # Backtracking
        states = np.zeros(T, dtype=int)
        states[-1] = np.argmax(delta[-1])
        
        for t in range(T-2, -1, -1):
            states[t] = psi[t+1, states[t+1]]
            
        return states
    
    def score(self, observations):
        """Compute the log probability of the observations under the model"""
        alpha, c = self.forward(observations)
        return -np.sum(np.log(c))  
