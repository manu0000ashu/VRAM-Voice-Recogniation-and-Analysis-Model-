import numpy as np
from hmm_model import HMM
import argparse
import pickle

def generate_sample_data(n_sequences=10, seq_length=20, n_states=3, n_observations=6):
    """Generate some sample data for demonstration"""
    # Create a simple HMM
    true_hmm = HMM(n_states, n_observations)
    
    # Make the transition matrix more structured
    true_hmm.A = np.eye(n_states) * 0.6 + np.ones((n_states, n_states)) * 0.4 / n_states
    
    # Make emission probabilities more distinct
    for i in range(n_states):
        true_hmm.B[i] = np.random.dirichlet(np.ones(n_observations) * 0.5)
    
    # Generate sequences
    sequences = []
    for _ in range(n_sequences):
        obs = []
        state = np.random.choice(n_states, p=true_hmm.pi)
        for _ in range(seq_length):
            obs.append(np.random.choice(n_observations, p=true_hmm.B[state]))
            state = np.random.choice(n_states, p=true_hmm.A[state])
        sequences.append(np.array(obs))
    
    return sequences, true_hmm

def main():
    parser = argparse.ArgumentParser(description='Train an HMM model')
    parser.add_argument('--n_states', type=int, default=3, help='Number of hidden states')
    parser.add_argument('--n_observations', type=int, default=6, help='Number of possible observations')
    parser.add_argument('--n_sequences', type=int, default=10, help='Number of training sequences')
    parser.add_argument('--seq_length', type=int, default=20, help='Length of each sequence')
    parser.add_argument('--max_iter', type=int, default=100, help='Maximum number of training iterations')
    parser.add_argument('--output', type=str, default='hmm_model.pkl', help='Output model file')
    parser.add_argument('--generate_data', action='store_true', help='Generate synthetic data')
    
    args = parser.parse_args()
    
    if args.generate_data:
        print(f"Generating {args.n_sequences} sequences of length {args.seq_length}...")
        train_data, true_hmm = generate_sample_data(
            args.n_sequences, args.seq_length, args.n_states, args.n_observations
        )
        print("Example observation sequence:", train_data[0])
    else:
        # In a real scenario, you would load your data here
        raise NotImplementedError("Please implement data loading or use --generate_data")
    
    # Initialize and train the model
    print(f"\nTraining HMM with {args.n_states} states and {args.n_observations} possible observations...")
    model = HMM(args.n_states, args.n_observations)
    
    # Train on all sequences
    for i, seq in enumerate(train_data):
        print(f"\nTraining on sequence {i+1}/{len(train_data)}")
        model.train(seq, max_iter=args.max_iter)
    
    # Save the trained model
    with open(args.output, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {args.output}")
    
    # If we generated the data, print some comparison with the true model
    if args.generate_data:
        print("\nComparing with true model (if using generated data):")
        print("\nTrue transition matrix (A):")
        print(true_hmm.A)
        print("\nLearned transition matrix (A):")
        print(model.A)
        
        print("\nTrue emission matrix (B):")
        print(true_hmm.B)
        print("\nLearned emission matrix (B):")
        print(model.B)

if __name__ == "__main__":
    main()
