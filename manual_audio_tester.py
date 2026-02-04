import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import librosa
import warnings
warnings.filterwarnings('ignore')

class ManualAudioTester:
    """Manual testing interface for speaker verification"""
    
    def __init__(self, sample_rate=16000, embedding_dim=256):
        self.sample_rate = sample_rate
        self.embedding_dim = embedding_dim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load the trained model architecture
        class TestNetwork(nn.Module):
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
        
        self.network = TestNetwork(embedding_dim=embedding_dim).to(self.device)
        self.scaler = StandardScaler()
        self.speaker_embeddings = {}
        self.is_trained = False
        
        # Load the trained model
        self.load_model()
    
    def load_model(self):
        """Load the trained 85.35% model"""
        model_path = 'targeted_70_model.pkl'
        
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            print("Please make sure the model is trained and saved.")
            return False
        
        try:
            import pickle
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.network.load_state_dict(model_data['network'])
            self.scaler = model_data['scaler']
            self.speaker_embeddings = model_data['speaker_embeddings']
            self.is_trained = model_data['is_trained']
            
            print("✅ Successfully loaded trained speaker verification model!")
            print(f"🎯 Model trained with {len(self.speaker_embeddings)} speakers")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False
    
    def extract_features(self, audio_path):
        """Extract features using the proven method"""
        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            y, _ = librosa.effects.trim(y, top_db=20)
            y = librosa.util.normalize(y)
            
            # Extract MFCC (13 coefficients) - PROVEN METHOD
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            delta_mfcc = librosa.feature.delta(mfcc)
            
            # Combine and take statistics
            features = np.concatenate([mfcc, delta_mfcc], axis=0)
            
            # Take mean and std as fixed-length representation
            feat_mean = np.mean(features, axis=1)
            feat_std = np.std(features, axis=1)
            
            return np.concatenate([feat_mean, feat_std])
            
        except Exception as e:
            print(f"❌ Error extracting features from {audio_path}: {str(e)}")
            return None
    
    def compare_two_audios(self, audio_path1, audio_path2):
        """Compare two audio files and return detailed results"""
        if not self.is_trained:
            return {
                'error': 'Model not loaded',
                'success': False
            }
        
        # Check if files exist
        if not os.path.exists(audio_path1):
            return {
                'error': f'Audio file 1 not found: {audio_path1}',
                'success': False
            }
        
        if not os.path.exists(audio_path2):
            return {
                'error': f'Audio file 2 not found: {audio_path2}',
                'success': False
            }
        
        # Extract features
        feat1 = self.extract_features(audio_path1)
        feat2 = self.extract_features(audio_path2)
        
        if feat1 is None or feat2 is None:
            return {
                'error': 'Failed to extract features from one or both audio files',
                'success': False
            }
        
        # Normalize features
        feat1 = self.scaler.transform([feat1])[0]
        feat2 = self.scaler.transform([feat2])[0]
        
        # Get embeddings
        self.network.eval()
        with torch.no_grad():
            emb1 = self.network(torch.FloatTensor(feat1).unsqueeze(0).to(self.device))
            emb2 = self.network(torch.FloatTensor(feat2).unsqueeze(0).to(self.device))
        
        # Calculate similarity
        cosine_sim = cosine_similarity(emb1.cpu().numpy(), emb2.cpu().numpy())[0][0]
        euclidean_dist = np.linalg.norm(emb1.cpu().numpy() - emb2.cpu().numpy())
        
        # Make prediction
        threshold = 0.52  # Optimized threshold
        is_same_speaker = cosine_sim >= threshold
        
        # Confidence score
        confidence = abs(cosine_sim - threshold) / threshold * 100
        confidence = min(confidence, 100)
        
        return {
            'success': True,
            'audio1': audio_path1,
            'audio2': audio_path2,
            'similarity_score': float(cosine_sim),
            'euclidean_distance': float(euclidean_dist),
            'threshold_used': threshold,
            'is_same_speaker': bool(is_same_speaker),
            'confidence': float(confidence),
            'prediction': 'SAME SPEAKER' if is_same_speaker else 'DIFFERENT SPEAKERS',
            'recommendation': self.get_recommendation(cosine_sim, is_same_speaker)
        }
    
    def get_recommendation(self, similarity, is_same_speaker):
        """Get recommendation based on similarity score"""
        if similarity >= 0.8:
            return "Very high confidence - almost certainly the same speaker"
        elif similarity >= 0.6:
            return "High confidence - likely the same speaker"
        elif similarity >= 0.52:
            return "Moderate confidence - probably the same speaker"
        elif similarity >= 0.4:
            return "Low confidence - probably different speakers"
        else:
            return "Very low confidence - almost certainly different speakers"
    
    def interactive_test(self):
        """Interactive testing interface"""
        print("\n" + "="*80)
        print("🎤 MANUAL SPEAKER VERIFICATION TESTING")
        print("="*80)
        print("📋 Instructions:")
        print("1. Enter the path to two audio files")
        print("2. The model will compare them and tell you if they're from the same speaker")
        print("3. Type 'quit' to exit")
        print("4. Type 'help' for more options")
        print("="*80)
        
        while True:
            print("\n" + "-"*50)
            
            # Get first audio file
            audio1 = input("🎵 Enter path to first audio file (or 'quit'): ").strip()
            
            if audio1.lower() == 'quit':
                print("👋 Goodbye!")
                break
            elif audio1.lower() == 'help':
                self.show_help()
                continue
            elif audio1.lower() == 'list':
                self.list_available_audio()
                continue
            
            # Get second audio file
            audio2 = input("🎵 Enter path to second audio file: ").strip()
            
            if audio2.lower() == 'quit':
                print("👋 Goodbye!")
                break
            
            # Compare the two audio files
            print("\n🔄 Comparing audio files...")
            result = self.compare_two_audios(audio1, audio2)
            
            # Display results
            self.display_results(result)
    
    def show_help(self):
        """Show help information"""
        print("\n📖 HELP - Speaker Verification Testing")
        print("-" * 50)
        print("🎯 What this does:")
        print("   Compares two audio files and determines if they're from the same speaker")
        print("\n📁 Supported formats:")
        print("   WAV, MP3, FLAC, M4A (any format supported by librosa)")
        print("\n🎛️ Model performance:")
        print("   Training accuracy: 85.35%")
        print("   Test accuracy: 79.75%")
        print("   Threshold: 0.52")
        print("\n💡 Tips:")
        print("   • Use clear audio files (3-10 seconds recommended)")
        print("   • Files should contain speech only")
        print("   • Similar recording conditions work best")
        print("   • The model works best with English speech")
        print("\n📋 Commands:")
        print("   • 'help' - Show this help")
        print("   • 'list' - List available test audio files")
        print("   • 'quit' - Exit the program")
    
    def list_available_audio(self):
        """List available audio files in the dataset"""
        print("\n📁 Available Audio Files:")
        print("-" * 50)
        
        # Look for audio files in the dataset
        audio_dir = '/Users/ashirwadbhardwaj/VCAS/data/fluent_speech_commands/fluent_speech_commands_dataset/wavs'
        
        if os.path.exists(audio_dir):
            print(f"📂 Dataset directory: {audio_dir}")
            
            # List some sample files
            for root, dirs, files in os.walk(audio_dir):
                for file in files[:10]:  # Show first 10 files
                    if file.endswith(('.wav', '.mp3', '.flac')):
                        full_path = os.path.join(root, file)
                        print(f"   🎵 {full_path}")
                
                if len(files) > 10:
                    print(f"   ... and {len(files) - 10} more files")
                break
        else:
            print("❌ Dataset directory not found")
            print("💡 You can still test with any audio file path")
    
    def display_results(self, result):
        """Display comparison results"""
        print("\n" + "="*60)
        print("🔍 COMPARISON RESULTS")
        print("="*60)
        
        if not result['success']:
            print(f"❌ Error: {result['error']}")
            return
        
        print(f"🎵 Audio 1: {os.path.basename(result['audio1'])}")
        print(f"🎵 Audio 2: {os.path.basename(result['audio2'])}")
        print(f"📊 Similarity Score: {result['similarity_score']:.4f}")
        print(f"📏 Euclidean Distance: {result['euclidean_distance']:.4f}")
        print(f"🎯 Threshold: {result['threshold_used']}")
        print(f"💯 Confidence: {result['confidence']:.1f}%")
        
        # Prediction with color coding
        prediction = result['prediction']
        if 'SAME' in prediction:
            print(f"\n🎉 PREDICTION: {prediction}")
        else:
            print(f"\n🚫 PREDICTION: {prediction}")
        
        print(f"💡 Recommendation: {result['recommendation']}")
        
        # Additional analysis
        print(f"\n📈 Analysis:")
        if result['similarity_score'] >= 0.8:
            print("   ✅ Very strong match - characteristics are nearly identical")
        elif result['similarity_score'] >= 0.6:
            print("   ✅ Strong match - many characteristics align")
        elif result['similarity_score'] >= 0.52:
            print("   ⚠️  Moderate match - some characteristics align")
        elif result['similarity_score'] >= 0.4:
            print("   ❌ Weak match - few characteristics align")
        else:
            print("   ❌ No match - characteristics are very different")
        
        print("="*60)

def main():
    """Main function for manual testing"""
    print("🎤 SPEAKER VERIFICATION - MANUAL TESTING")
    print("Loading model...")
    
    # Initialize the tester
    tester = ManualAudioTester()
    
    if not tester.is_trained:
        print("❌ Failed to load model. Please train the model first.")
        return
    
    print("✅ Model loaded successfully!")
    
    # Start interactive testing
    tester.interactive_test()

if __name__ == "__main__":
    main()
