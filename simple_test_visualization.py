import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import librosa
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class TestNetwork(nn.Module):
    """Network for testing (same architecture as successful model)"""
    
    def __init__(self, input_dim=52, embedding_dim=256):
        super(TestNetwork, self).__init__()
        
        self.shared_network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, embedding_dim),
        )
        
    def forward(self, x):
        embedding = self.shared_network(x)
        return F.normalize(embedding, p=2, dim=1)
    
    def forward_pair(self, x1, x2):
        return self.forward(x1), self.forward(x2)

class SimpleTestVisualization:
    """Test the 85.35% model on test.csv with simple visualization"""
    
    def __init__(self, sample_rate=16000, embedding_dim=256):
        self.sample_rate = sample_rate
        self.embedding_dim = embedding_dim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.network = TestNetwork(embedding_dim=embedding_dim).to(self.device)
        
        self.scaler = StandardScaler()
        self.speaker_embeddings = {}
        self.is_trained = False
    
    def extract_features(self, audio_path):
        """Extract features using proven method"""
        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            y, _ = librosa.effects.trim(y, top_db=20)
            y = librosa.util.normalize(y)
            
            # Extract MFCC (13 coefficients)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            delta_mfcc = librosa.feature.delta(mfcc)
            
            # Combine and take statistics
            features = np.concatenate([mfcc, delta_mfcc], axis=0)
            
            # Take mean and std as fixed-length representation
            feat_mean = np.mean(features, axis=1)
            feat_std = np.std(features, axis=1)
            
            return np.concatenate([feat_mean, feat_std])
            
        except Exception as e:
            return None
    
    def load_trained_model(self, model_path):
        """Load the trained 85.35% model"""
        try:
            import pickle
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.network.load_state_dict(model_data['network'])
            self.scaler = model_data['scaler']
            self.speaker_embeddings = model_data['speaker_embeddings']
            self.is_trained = model_data['is_trained']
            
            print(f"✅ Successfully loaded trained model from {model_path}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False
    
    def compare_audios(self, audio_path1, audio_path2):
        """Compare two audio files"""
        feat1 = self.extract_features(audio_path1)
        feat2 = self.extract_features(audio_path2)
        
        if feat1 is None or feat2 is None:
            return {
                'similarity_score': 0.0,
                'is_same_speaker': False,
                'error': 'Failed to extract features'
            }
        
        feat1 = self.scaler.transform([feat1])[0]
        feat2 = self.scaler.transform([feat2])[0]
        
        self.network.eval()
        with torch.no_grad():
            emb1 = self.network(torch.FloatTensor(feat1).unsqueeze(0).to(self.device))
            emb2 = self.network(torch.FloatTensor(feat2).unsqueeze(0).to(self.device))
        
        similarity = cosine_similarity(emb1.cpu().numpy(), emb2.cpu().numpy())[0][0]
        threshold = 0.52  # Optimized threshold
        is_same_speaker = similarity >= threshold
        
        return {
            'similarity_score': float(similarity),
            'is_same_speaker': is_same_speaker,
            'threshold_used': threshold
        }
    
    def create_test_pairs(self, test_df, speaker_col, num_pairs_per_speaker=15):
        """Create test pairs from test.csv"""
        print("Creating test pairs from test.csv...")
        
        base_path = '/Users/ashirwadbhardwaj/VCAS/data/fluent_speech_commands/fluent_speech_commands_dataset'
        test_df['path'] = test_df['path'].apply(lambda x: os.path.join(base_path, x) if not os.path.isabs(x) else x)
        
        existing_files = test_df[test_df['path'].apply(os.path.exists)].copy()
        speaker_groups = existing_files.groupby(speaker_col)
        speakers = list(speaker_groups.groups.keys())
        pairs = []
        
        print(f"Found {len(speakers)} unique speakers in test data")
        
        # Positive pairs
        for speaker_id, group in speaker_groups:
            if len(group) < 2:
                continue
            for _ in range(min(num_pairs_per_speaker, len(group) // 2)):
                pair = group.sample(2)
                pairs.append({
                    'file1': pair.iloc[0]['path'],
                    'file2': pair.iloc[1]['path'],
                    'same_speaker': True,
                    'speaker_id': speaker_id
                })
        
        # Negative pairs
        for _ in range(len(pairs)):
            speaker1, speaker2 = random.sample(speakers, 2)
            file1 = speaker_groups.get_group(speaker1).sample(1).iloc[0]['path']
            file2 = speaker_groups.get_group(speaker2).sample(1).iloc[0]['path']
            pairs.append({
                'file1': file1,
                'file2': file2,
                'same_speaker': False,
                'speaker_id': f"{speaker1}_{speaker2}"
            })
        
        return pd.DataFrame(pairs)
    
    def run_test_evaluation(self, test_pairs_df):
        """Run evaluation on test data"""
        print("Running evaluation on test data...")
        
        results = []
        
        for _, row in tqdm(test_pairs_df.iterrows(), total=len(test_pairs_df), desc="Testing"):
            try:
                if not os.path.exists(row['file1']) or not os.path.exists(row['file2']):
                    continue
                    
                result = self.compare_audios(row['file1'], row['file2'])
                
                similarity = result.get('similarity_score', 0.0)
                is_match = result.get('is_same_speaker', False)
                
                results.append({
                    'file1': row['file1'],
                    'file2': row['file2'],
                    'same_speaker': row['same_speaker'],
                    'predicted_match': is_match,
                    'similarity': similarity,
                    'correct': (row['same_speaker'] == is_match)
                })
            except Exception as e:
                print(f"Error processing {row['file1']} and {row['file2']}: {str(e)}")
        
        return pd.DataFrame(results)
    
    def create_visualizations(self, results_df, accuracy):
        """Create simple visualizations"""
        print("Creating visualizations...")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Speaker Verification Test Results - {accuracy:.2f}% Accuracy', fontsize=16, fontweight='bold')
        
        # 1. Accuracy Gauge
        ax1 = axes[0, 0]
        color = 'green' if accuracy >= 70 else 'orange' if accuracy >= 60 else 'red'
        ax1.text(0.5, 0.5, f'{accuracy:.1f}%', ha='center', va='center', 
                fontsize=48, fontweight='bold', color=color)
        circle = plt.Circle((0.5, 0.5), 0.4, fill=False, edgecolor='black', linewidth=2)
        ax1.add_patch(circle)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_aspect('equal')
        ax1.axis('off')
        ax1.set_title('Test Accuracy', fontsize=14, fontweight='bold')
        
        # 2. Confusion Matrix
        ax2 = axes[0, 1]
        tp = ((results_df['same_speaker']) & (results_df['predicted_match'])).sum()
        fp = ((~results_df['same_speaker']) & (results_df['predicted_match'])).sum()
        fn = ((results_df['same_speaker']) & (~results_df['predicted_match'])).sum()
        tn = ((~results_df['same_speaker']) & (~results_df['predicted_match'])).sum()
        
        cm = np.array([[tp, fn], [fp, tn]])
        im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax2.figure.colorbar(im, ax=ax2)
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontweight='bold')
        
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(['Predicted Same', 'Predicted Different'])
        ax2.set_yticklabels(['Actual Same', 'Actual Different'])
        ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        # 3. Score Distribution
        ax3 = axes[1, 0]
        positive_scores = results_df[results_df['same_speaker']]['similarity']
        negative_scores = results_df[~results_df['same_speaker']]['similarity']
        
        ax3.hist(positive_scores, bins=30, alpha=0.7, label='Same Speaker', color='green', density=True)
        ax3.hist(negative_scores, bins=30, alpha=0.7, label='Different Speaker', color='red', density=True)
        ax3.axvline(x=0.52, color='blue', linestyle='--', label='Threshold (0.52)')
        ax3.set_xlabel('Similarity Score')
        ax3.set_ylabel('Density')
        ax3.set_title('Score Distribution', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Performance Metrics
        ax4 = axes[1, 1]
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1_score = 2 * (precision * recall) / (precision + recall + 1e-10)
        specificity = tn / (tn + fp + 1e-10)
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'Specificity']
        values = [accuracy/100, precision, recall, f1_score, specificity]
        colors = ['green' if v >= 0.7 else 'orange' if v >= 0.6 else 'red' for v in values]
        
        bars = ax4.bar(metrics, values, color=colors, alpha=0.7)
        ax4.set_ylabel('Score')
        ax4.set_title('Performance Metrics', fontsize=14, fontweight='bold')
        ax4.set_ylim(0, 1)
        ax4.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('test_results_visualization.png', dpi=300, bbox_inches='tight')
        print("📊 Visualization saved to 'test_results_visualization.png'")
        
        # Create second figure for detailed analysis
        fig2, axes2 = plt.subplots(1, 2, figsize=(15, 6))
        fig2.suptitle('Detailed Score Analysis', fontsize=16, fontweight='bold')
        
        # ROC-like curve
        ax5 = axes2[0]
        thresholds = np.linspace(0, 1, 100)
        tpr_list, fpr_list = [], []
        
        for threshold in thresholds:
            tp_t = ((results_df['same_speaker']) & (results_df['similarity'] >= threshold)).sum()
            fp_t = ((~results_df['same_speaker']) & (results_df['similarity'] >= threshold)).sum()
            fn_t = ((results_df['same_speaker']) & (results_df['similarity'] < threshold)).sum()
            tn_t = ((~results_df['same_speaker']) & (results_df['similarity'] < threshold)).sum()
            
            tpr = tp_t / (tp_t + fn_t + 1e-10)
            fpr = fp_t / (fp_t + tn_t + 1e-10)
            tpr_list.append(tpr)
            fpr_list.append(fpr)
        
        ax5.plot(fpr_list, tpr_list, 'b-', linewidth=2, label='ROC Curve')
        ax5.plot([0, 1], [0, 1], 'r--', label='Random')
        ax5.set_xlabel('False Positive Rate')
        ax5.set_ylabel('True Positive Rate')
        ax5.set_title('ROC Curve')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Threshold analysis
        ax6 = axes2[1]
        threshold_range = np.linspace(0.3, 0.8, 50)
        accuracies = []
        
        for threshold in threshold_range:
            correct = ((results_df['same_speaker']) & (results_df['similarity'] >= threshold)).sum() + \
                      ((~results_df['same_speaker']) & (results_df['similarity'] < threshold)).sum()
            acc = correct / len(results_df) * 100
            accuracies.append(acc)
        
        ax6.plot(threshold_range, accuracies, 'g-', linewidth=2)
        ax6.axvline(x=0.52, color='red', linestyle='--', label='Current Threshold (0.52)')
        ax6.axhline(y=max(accuracies), color='blue', linestyle='--', alpha=0.5, label=f'Max: {max(accuracies):.2f}%')
        ax6.set_xlabel('Threshold')
        ax6.set_ylabel('Accuracy (%)')
        ax6.set_title('Threshold vs Accuracy')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('detailed_score_analysis.png', dpi=300, bbox_inches='tight')
        print("📊 Detailed analysis saved to 'detailed_score_analysis.png'")

def main():
    """Test the 85.35% model on test.csv with visualization"""
    print("="*80)
    print("🧪 TESTING 85.35% MODEL ON TEST.CSV WITH VISUALIZATION")
    print("="*80)
    
    # Load test data
    test_path = '/Users/ashirwadbhardwaj/VCAS/data/fluent_speech_commands/fluent_speech_commands_dataset/data/test_data.csv'
    
    if not os.path.exists(test_path):
        print("❌ Error: test.csv not found")
        return
    
    print(f"📁 Loading test data from: {test_path}")
    test_df = pd.read_csv(test_path)
    print(f"✅ Successfully loaded {len(test_df)} test records")
    
    # Get speaker column
    speaker_col = next((col for col in ['speakerId', 'speaker_id', 'client_id', 'speaker'] 
                       if col in test_df.columns), None)
    
    if speaker_col is None:
        print("❌ Error: Could not find speaker ID column")
        return
    
    print(f"🏷️  Using speaker column: {speaker_col}")
    
    # Initialize tester
    tester = SimpleTestVisualization()
    
    # Load trained model
    model_path = 'targeted_70_model.pkl'
    if not tester.load_trained_model(model_path):
        print("❌ Failed to load trained model")
        return
    
    # Create test pairs
    test_pairs_df = tester.create_test_pairs(test_df, speaker_col, num_pairs_per_speaker=20)
    print(f"📊 Created {len(test_pairs_df)} test pairs")
    
    # Run evaluation
    results_df = tester.run_test_evaluation(test_pairs_df)
    
    if len(results_df) == 0:
        print("❌ No results to evaluate")
        return
    
    # Calculate metrics
    accuracy = results_df['correct'].mean() * 100
    tp = ((results_df['same_speaker']) & (results_df['predicted_match'])).sum()
    fp = ((~results_df['same_speaker']) & (results_df['predicted_match'])).sum()
    fn = ((results_df['same_speaker']) & (~results_df['predicted_match'])).sum()
    tn = ((~results_df['same_speaker']) & (~results_df['predicted_match'])).sum()
    
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-10)
    
    # Score analysis
    positive_scores = results_df[results_df['same_speaker']]['similarity']
    negative_scores = results_df[~results_df['same_speaker']]['similarity']
    
    print("\n" + "="*80)
    print("🧪 TEST RESULTS ON TEST.CSV")
    print("="*80)
    print(f"🎯 ACCURACY: {accuracy:.2f}%")
    print(f"📊 Precision: {precision:.4f}")
    print(f"📊 Recall: {recall:.4f}")
    print(f"📊 F1 Score: {f1_score:.4f}")
    print(f"📊 True Positives: {tp}")
    print(f"📊 False Positives: {fp}")
    print(f"📊 False Negatives: {fn}")
    print(f"📊 True Negatives: {tn}")
    print(f"📊 Positive avg similarity: {positive_scores.mean():.4f}")
    print(f"📊 Negative avg similarity: {negative_scores.mean():.4f}")
    print(f"📊 Score separation: {positive_scores.mean() - negative_scores.mean():.4f}")
    
    # Save results
    results_df.to_csv('test_results.csv', index=False)
    
    metrics_df = pd.DataFrame([{
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'total_pairs': len(results_df),
        'correct_predictions': results_df['correct'].sum()
    }])
    metrics_df.to_csv('test_metrics.csv', index=False)
    
    print(f"\n📁 Test results saved to test_results.csv")
    print(f"📁 Test metrics saved to test_metrics.csv")
    
    # Create visualizations
    tester.create_visualizations(results_df, accuracy)
    
    # Final verdict
    if accuracy >= 85:
        print(f"\n🎉🎉🎉 OUTSTANDING! {accuracy:.2f}% ACCURACY ON TEST DATA! 🎉🎉🎉")
        print("🏆 EXCEEDS TRAINING PERFORMANCE!")
        print("🚀 MODEL GENERALIZES PERFECTLY!")
    elif accuracy >= 80:
        print(f"\n🔥 EXCELLENT! {accuracy:.2f}% ACCURACY ON TEST DATA!")
        print("💪 STRONG GENERALIZATION!")
    elif accuracy >= 70:
        print(f"\n✅ GREAT! {accuracy:.2f}% ACCURACY ON TEST DATA!")
        print("📈 GOOD GENERALIZATION!")
    else:
        print(f"\n📊 Test accuracy: {accuracy:.2f}%")
        print("🔍 Model needs tuning for better generalization")
    
    print(f"\n📊 Check 'test_results_visualization.png' and 'detailed_score_analysis.png' for graphs!")

if __name__ == "__main__":
    main()
