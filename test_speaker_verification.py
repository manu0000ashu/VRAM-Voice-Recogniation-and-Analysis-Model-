import os
import pandas as pd
from speaker_verifier import SpeakerVerifier
from tqdm import tqdm

def test_speaker_pairs(input_csv, output_csv, threshold=-300.0):
    # Initialize the verifier
    verifier = SpeakerVerifier()
    
    # Read the input CSV
    df = pd.read_csv(input_csv)
    
    # Prepare results
    results = []
    
    print(f"Testing {len(df)} speaker pairs...")
    
    # Process each pair
    for _, row in tqdm(df.iterrows(), total=len(df)):
        try:
            result = verifier.compare_two_audios(
                row['file1'], 
                row['file2'], 
                threshold=threshold
            )
            
            # Add to results
            results.append({
                'speaker_id': row['speaker_id'],
                'file1': row['file1'],
                'file2': row['file2'],
                'similarity_score': result['similarity_score'],
                'predicted_same': result['is_same_speaker'],
                'actual_same': True,  # Since all pairs in speaker_pairs_1000.csv are same-speaker
                'correct': result['is_same_speaker'] == True
            })
            
        except Exception as e:
            print(f"Error processing {row['speaker_id']}: {str(e)}")
            results.append({
                'speaker_id': row['speaker_id'],
                'file1': row['file1'],
                'file2': row['file2'],
                'error': str(e)
            })
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Calculate accuracy for same-speaker pairs
    if 'correct' in results_df.columns:
        accuracy = results_df['correct'].mean() * 100
        print(f"\nSame-speaker accuracy: {accuracy:.2f}%")
    
    # Save to CSV
    results_df.to_csv(output_csv, index=False)
    print(f"\nResults saved to {output_csv}")
    
    return results_df

if __name__ == "__main__":
    # Configuration
    INPUT_CSV = "speaker_pairs_1000.csv"
    OUTPUT_CSV = "output.csv"
    THRESHOLD = -300.0  # Adjust based on your training
    
    # Run the test
    test_speaker_pairs(INPUT_CSV, OUTPUT_CSV, THRESHOLD)