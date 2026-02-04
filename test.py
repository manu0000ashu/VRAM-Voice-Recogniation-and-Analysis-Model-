import numpy as np
import pickle
import argparse
from hmm_model import HMM

def load_model(model_path):
    """Load a trained HMM model from file"""
    with open(model_path, 'rb') as f:
        return pickle.load(f)

def main():
    parser = argparse.ArgumentParser(description='Test a trained HMM model')
    parser.add_argument('--model', type=str, required=True, help='Path to the trained model file')
    parser.add_argument('--n_sequences', type=int, default=3, help='Number of test sequences to generate')
    parser.add_argument('--seq_length', type=int, default=15, help='Length of test sequences')
    
    args = parser.parse_args()
    
    # Load the trained model
    print(f"Loading model from {args.model}")
    model = load_model(args.model)
    
    print(f"\nModel loaded with {model.n_states} hidden states and {model.n_observations} possible observations")
    
    # Generate some test sequences
    print("\nGenerating test sequences...")
    for i in range(args.n_sequences):
        # Generate a random initial state
        state = np.random.choice(model.n_states, p=model.pi)
        obs_sequence = []
        state_sequence = [state]
        
        # Generate the sequence
        for _ in range(args.seq_length):
            # Generate observation
            obs = np.random.choice(model.n_observations, p=model.B[state])
            obs_sequence.append(obs)
            
            # Transition to next state
            state = np.random.choice(model.n_states, p=model.A[state])
            state_sequence.append(state)
        
        print(f"\nTest Sequence {i+1}:")
        print(f"Observations: {obs_sequence}")
        print(f"True States:  {state_sequence[:-1]}")
        
        # Predict the most likely state sequence
        predicted_states = model.predict(np.array(obs_sequence))
        print(f"Predicted States: {predicted_states}")
        
        # Calculate accuracy
        accuracy = np.mean(np.array(state_sequence[:-1]) == predicted_states)
        print(f"Prediction Accuracy: {accuracy*100:.2f}%")
        
        # Calculate log probability of the sequence
        log_prob = model.score(np.array(obs_sequence))
        print(f"Log Probability: {log_prob:.4f}")

if __name__ == "__main__":
    main()
