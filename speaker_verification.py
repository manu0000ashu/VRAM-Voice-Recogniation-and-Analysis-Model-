import os
import numpy as np
import pickle
from tqdm import tqdm
from hmm_model import HMM
from audio_processor import AudioProcessor

class SpeakerVerifier:
    def __init__(self, model_dir='speaker_models'):
        """Initialize the speaker verification system.
        
        Args:
            model_dir: Directory to store speaker models
        """
        self.model_dir = model_dir
        self.processor = AudioProcessor()
        self.speaker_models = {}
        os.makedirs(model_dir, exist_ok=True)
    
    def train_speaker_model(self, speaker_id, audio_paths):
        """Train an HMM model for a specific speaker.
        
        Args:
            speaker_id: Unique identifier for the speaker
            audio_paths: List of audio file paths for training
            
        Returns:
            The trained HMM model or None if training fails
        """
        if not audio_paths:
            print(f"No audio files provided for speaker {speaker_id}")
            return None
            
        all_observations = []
        for audio_path in tqdm(audio_paths, desc=f"Processing speaker {speaker_id}"):
            try:
                observations, _ = self.processor.audio_to_observations(audio_path)
                if len(observations) > 0:  # Only add non-empty observations
                    all_observations.append(observations)
            except Exception as e:
                print(f"Error processing {os.path.basename(audio_path)}: {e}")
        
        if not all_observations:
            print(f"No valid audio files for speaker {speaker_id}")
            return None
            
        # Train HMM
        n_states = 5  # Can be tuned based on your needs
        n_observations = 100  # Should match AudioProcessor's n_clusters
        
        hmm = HMM(n_states, n_observations)
        hmm.train(all_observations, n_iter=15)  # Reduced iterations for faster training
        
        # Save the model
        self._save_speaker_model(speaker_id, hmm)
        return hmm
    
    def _save_speaker_model(self, speaker_id, model):
        """Save a speaker model to disk."""
        model_path = os.path.join(self.model_dir, f"speaker_{speaker_id}.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        self.speaker_models[speaker_id] = model
    
    def load_speaker_model(self, speaker_id):
        """Load a speaker model from disk."""
        if speaker_id in self.speaker_models:
            return self.speaker_models[speaker_id]
            
        model_path = os.path.join(self.model_dir, f"speaker_{speaker_id}.pkl")
        if os.path.exists(model_path):
            try:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                    self.speaker_models[speaker_id] = model
                    return model
            except Exception as e:
                print(f"Error loading model for speaker {speaker_id}: {e}")
        return None
    
    def verify_speaker(self, audio_path, claimed_speaker_id, threshold=-500.0):
        """Verify if the audio matches the claimed speaker.
        
        Args:
            audio_path: Path to the test audio file
            claimed_speaker_id: ID of the claimed speaker
            threshold: Log probability threshold for verification
            
        Returns:
            tuple: (is_same_speaker, log_prob)
        """
        hmm = self.load_speaker_model(claimed_speaker_id)
        if hmm is None:
            print(f"No model found for speaker {claimed_speaker_id}")
            return False, float('-inf')
        
        try:
            observations, _ = self.processor.audio_to_observations(audio_path)
            if len(observations) == 0:
                print("No valid features extracted from the audio")
                return False, float('-inf')
                
            alpha, c = hmm.forward(observations)
            log_prob = -np.sum(np.log(c + 1e-10))  # Add small constant to avoid log(0)
            
            return log_prob >= threshold, log_prob
            
        except Exception as e:
            print(f"Error processing {os.path.basename(audio_path)}: {e}")
            return False, float('-inf')
    
    def compare_speakers(self, audio_path1, audio_path2, threshold=-500.0):
        """Compare two audio samples to determine if they're from the same speaker.
        
        Args:
            audio_path1: Path to first audio file
            audio_path2: Path to second audio file
            threshold: Log probability threshold for verification
            
        Returns:
            tuple: (is_same_speaker, log_prob)
        """
        try:
            # Extract features from both audio files
            obs1, _ = self.processor.audio_to_observations(audio_path1)
            obs2, _ = self.processor.audio_to_observations(audio_path2)
            
            if len(obs1) == 0 or len(obs2) == 0:
                print("Error: Could not extract features from one or both audio files")
                return False, float('-inf')
            
            # Train a temporary HMM on the first audio
            n_states = 5
            n_observations = 100
            hmm = HMM(n_states, n_observations)
            hmm.train([obs1], n_iter=10)  # Fewer iterations for speed
            
            # Score the second audio
            alpha, c = hmm.forward(obs2)
            log_prob = -np.sum(np.log(c + 1e-10))  # Add small constant to avoid log(0)
            
            return log_prob >= threshold, log_prob
            
        except Exception as e:
            print(f"Error comparing audio files: {e}")
            return False, float('-inf')

def main():
    """Example usage of the SpeakerVerifier class."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Speaker Verification System')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a speaker model')
    train_parser.add_argument('speaker_id', help='Speaker ID')
    train_parser.add_argument('audio_files', nargs='+', help='Audio files for training')
    
    # Verify command
    verify_parser = subparsers.add_parser('verify', help='Verify a speaker')
    verify_parser.add_argument('speaker_id', help='Claimed speaker ID')
    verify_parser.add_argument('audio_file', help='Audio file to verify')
    verify_parser.add_argument('--threshold', type=float, default=-500.0, 
                             help='Verification threshold (default: -500.0)')
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare two audio files')
    compare_parser.add_argument('audio_file1', help='First audio file')
    compare_parser.add_argument('audio_file2', help='Second audio file')
    compare_parser.add_argument('--threshold', type=float, default=-500.0,
                              help='Verification threshold (default: -500.0)')
    
    args = parser.parse_args()
    verifier = SpeakerVerifier()
    
    if args.command == 'train':
        print(f"Training model for speaker {args.speaker_id}...")
        verifier.train_speaker_model(args.speaker_id, args.audio_files)
        print("Training complete!")
        
    elif args.command == 'verify':
        print(f"Verifying speaker {args.speaker_id}...")
        is_same, score = verifier.verify_speaker(args.audio_file, args.speaker_id, args.threshold)
        print(f"Same speaker: {is_same}, Score: {score:.2f}")
        
    elif args.command == 'compare':
        print("Comparing audio files...")
        is_same, score = verifier.compare_speakers(args.audio_file1, args.audio_file2, args.threshold)
        print(f"Same speaker: {is_same}, Score: {score:.2f}")
        
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
