import os
import pandas as pd
from speaker_verifier import SpeakerVerifier
import numpy as np

class SpeakerTrainer:
    def __init__(self, initial_threshold=-500.0):
        self.verifier = SpeakerVerifier()
        self.threshold = initial_threshold
        self.similarities = []  # Store similarity scores for analysis
    
    def train_on_pair(self, file1, file2):
        """Train on a pair of audio files from the same speaker"""
        try:
            # Get the similarity score
            result = self.verifier.compare_two_audios(file1, file2, self.threshold)
            similarity = result['similarity_score']
            self.similarities.append(similarity)
            
            # Print progress
            print(f"Files: {os.path.basename(file1)[:15]}... vs {os.path.basename(file2)[:15]}...")
            print(f"Similarity: {similarity:.2f}")
            
            # Adjust threshold to be more lenient if needed
            if similarity < self.threshold:
                # Move threshold closer to the similarity score
                self.threshold = similarity * 0.9  # 90% of the similarity score
                print(f"⚠️  Adjusted threshold to: {self.threshold:.2f}")
            
            return similarity
            
        except Exception as e:
            print(f"❌ Error processing files: {str(e)}")
            return None

def main():
    print("Starting Same-Speaker Training...")
    print("="*50)
    
    # Initialize trainer
    trainer = SpeakerTrainer(initial_threshold=-500.0)
    
    # Read the speaker pairs
    df = pd.read_csv('speaker_pairs.csv')
    
    print(f"\nFound {len(df)} speaker pairs to train on")
    
    # Train on each pair
    for idx, row in df.iterrows():
        print(f"\n--- Training on speaker {row['speaker_id']} ---")
        similarity = trainer.train_on_pair(row['file1'], row['file2'])
        
        if similarity is not None:
            status = "✅" if similarity > trainer.threshold else "❌"
            print(f"{status} Current threshold: {trainer.threshold:.2f}")
    
    # Final evaluation
    print("\n" + "="*50)
    print("Training Complete!")
    print(f"Final threshold: {trainer.threshold:.2f}")
    
    # Calculate statistics
    if trainer.similarities:
        avg_similarity = np.mean(trainer.similarities)
        min_similarity = min(trainer.similarities)
        max_similarity = max(trainer.similarities)
        
        print("\nSimilarity Statistics:")
        print(f"Average: {avg_similarity:.2f}")
        print(f"Minimum: {min_similarity:.2f}")
        print(f"Maximum: {max_similarity:.2f}")
        
        # Recommended threshold (slightly below minimum similarity)
        recommended_threshold = min_similarity * 1.1  # 10% buffer
        print(f"\nRecommended threshold: {recommended_threshold:.2f}")

if __name__ == "__main__":
    main()