import os
import pandas as pd

def analyze_file_importance():
    """Analyze which files are important vs not important to HMM model"""
    
    print("="*80)
    print("📁 HMM MODEL FILE IMPORTANCE ANALYSIS")
    print("="*80)
    
    # Define important files (keep all outputs and core model files)
    important_files = {
        # Core HMM Model Files
        'hmm_model.py': 'Core HMM implementation',
        'audio_processor.py': 'Audio processing utilities',
        
        # Output Files (ALL are important)
        'evaluation_metrics.csv': 'Model evaluation results',
        'advanced_evaluation_metrics.csv': 'Advanced model metrics',
        'improved_evaluation_metrics.csv': 'Improved model metrics',
        'final_siamese_metrics.csv': 'Final Siamese model metrics',
        'optimized_final_metrics.csv': 'Optimized final model metrics',
        'targeted_70_metrics.csv': 'Targeted 70% model metrics',
        'test_metrics.csv': 'Test dataset metrics',
        'ultra_high_accuracy_metrics.csv': 'Ultra high accuracy metrics',
        
        # Model Files (trained models)
        'speaker_model.joblib': 'Original trained model',
        'advanced_speaker_model.pkl': 'Advanced trained model',
        'improved_speaker_model.pkl': 'Improved trained model',
        'ultimate_speaker_model.pkl': 'Ultimate trained model',
        'next_gen_speaker_model.pkl': 'Next generation trained model',
        'scalable_siamese_model.pkl': 'Scalable Siamese model',
        'final_siamese_model.pkl': 'Final Siamese model',
        'optimized_final_model.pkl': 'Optimized final model',
        'targeted_70_model.pkl': 'Targeted 70% model',
        'ultra_high_accuracy_model.pkl': 'Ultra high accuracy model',
        
        # Result Files (ALL are important)
        'output.csv': 'Original model results',
        'advanced_output.csv': 'Advanced model results',
        'improved_output.csv': 'Improved model results',
        'ultimate_output.csv': 'Ultimate model results',
        'next_gen_output.csv': 'Next generation model results',
        'final_siamese_results.csv': 'Final Siamese model results',
        'optimized_final_results.csv': 'Optimized final model results',
        'targeted_70_results.csv': 'Targeted 70% model results',
        'test_results.csv': 'Test dataset results',
        'ultra_high_accuracy_results.csv': 'Ultra high accuracy results',
        
        # Visualization Files (ALL are important)
        'model_performance_evolution.png': 'Performance evolution chart',
        'test_results_visualization.png': 'Test results visualization',
        'detailed_score_analysis.png': 'Detailed score analysis',
        'technical_architecture_flow.png': 'Technical architecture diagram',
        'technology_stack_analysis.png': 'Technology stack analysis',
        'detailed_data_flow.png': 'Detailed data flow diagram',
        'epoch_progress_analysis.png': 'Epoch progress analysis',
        
        # Research Documentation (ALL are important)
        'comprehensive_speaker_verification_research_paper.txt': 'Research paper text',
        'comprehensive_speaker_verification_research_paper.md': 'Research paper markdown',
        'research_paper_summary.txt': 'Research paper summary',
        
        # Testing Tools (important for validation)
        'fast_audio_test.py': 'Fast audio testing tool',
        'quick_audio_test.py': 'Quick audio testing tool',
        'manual_audio_tester.py': 'Manual audio testing tool',
        
        # Analysis Tools (important for insights)
        'achievement_summary.py': 'Achievement summary generator',
        'epoch_progress_analysis.py': 'Epoch progress analyzer',
        'comprehensive_research_paper.py': 'Research paper generator',
        'technical_architecture_analysis.py': 'Technical architecture analyzer',
        
        # Audio Input Files (important for testing)
        'audio input /': 'Custom audio input files',
        'audio input /WhatsApp Audio 2026-01-31 at 13.23.04.wav': 'Test audio file 1',
        'audio input /WhatsApp Audio 2026-01-31 at 13.23.10.wav': 'Test audio file 2',
    }
    
    # Define non-important files (experimental, old versions, cache, etc.)
    non_important_files = {
        # Cache files (can be regenerated)
        '__pycache__/': 'Python cache directory',
        '__pycache__/*.pyc': 'Compiled Python files',
        
        # Experimental/Development files (not used in final model)
        'siamese_test_env.py': 'Siamese test environment (experimental)',
        'scalable_siamese_verifier.py': 'Scalable Siamese (experimental)',
        'self_learning_verifier.py': 'Self-learning verifier (experimental)',
        'ultra_high_accuracy_verifier.py': 'Ultra high accuracy (experimental)',
        'play_speaker_pairs.py': 'Speaker pairs player (utility)',
        
        # Old/Deprecated versions
        'speaker_verifier.py': 'Original speaker verifier (deprecated)',
        'optimized_verifier.py': 'Optimized verifier (old version)',
        
        # Utility scripts (not core to model)
        'create_speaker_pairs.py': 'Pair creation utility',
        'create_speaker_pairs_large.py': 'Large pair creation utility',
        'model_comparison.py': 'Model comparison utility',
        
        # Evaluation scripts (can be regenerated)
        'evaluate_speaker_verification.py': 'Evaluation script',
        'evaluate_advanced_verifier.py': 'Advanced evaluation script',
        'evaluate_improved_verifier.py': 'Improved evaluation script',
        'evaluate_ultimate_verifier.py': 'Ultimate evaluation script',
        'evaluate_next_gen_verifier.py': 'Next gen evaluation script',
        'final_siamese_evaluation.py': 'Final Siamese evaluation script',
        
        # Development verifiers (not final model)
        'advanced_speaker_verifier.py': 'Advanced verifier (development)',
        'improved_speaker_verifier.py': 'Improved verifier (development)',
        'ultimate_speaker_verifier.py': 'Ultimate verifier (development)',
        'next_gen_verifier.py': 'Next gen verifier (development)',
    }
    
    # Get all files in directory
    hmm_dir = '/Users/ashirwadbhardwaj/VCAS/HMM'
    all_files = []
    
    for root, dirs, files in os.walk(hmm_dir):
        for file in files:
            rel_path = os.path.relpath(os.path.join(root, file), hmm_dir)
            all_files.append(rel_path)
        
        for dir_name in dirs:
            rel_path = os.path.relpath(os.path.join(root, dir_name), hmm_dir)
            if not rel_path.startswith('__pycache__'):
                all_files.append(rel_path + '/')
    
    # Categorize files
    important = []
    non_important = []
    uncategorized = []
    
    for file_path in all_files:
        # Check if file is important
        is_important = False
        for imp_file in important_files:
            if file_path == imp_file or file_path.startswith(imp_file.rstrip('/')):
                important.append((file_path, important_files[imp_file]))
                is_important = True
                break
        
        if not is_important:
            # Check if file is non-important
            is_non_important = False
            for non_imp_file in non_important_files:
                if file_path == non_imp_file or file_path.startswith(non_imp_file.rstrip('/')):
                    non_important.append((file_path, non_important_files[non_imp_file]))
                    is_non_important = True
                    break
            
            if not is_non_important:
                uncategorized.append(file_path)
    
    # Generate report
    print(f"\n📊 FILE ANALYSIS SUMMARY:")
    print(f"• Total files found: {len(all_files)}")
    print(f"• Important files: {len(important)}")
    print(f"• Non-important files: {len(non_important)}")
    print(f"• Uncategorized files: {len(uncategorized)}")
    
    print(f"\n" + "="*80)
    print("🗂️ FILES THAT ARE NOT IMPORTANT TO HMM MODEL")
    print("="*80)
    
    if non_important:
        print(f"\n❌ NON-IMPORTANT FILES ({len(non_important)} files):")
        print("-" * 60)
        
        categories = {}
        for file_path, reason in non_important:
            category = reason.split('(')[0].strip()
            if category not in categories:
                categories[category] = []
            categories[category].append(file_path)
        
        for category, files in sorted(categories.items()):
            print(f"\n📁 {category}:")
            for file_path in sorted(files):
                print(f"   • {file_path}")
    else:
        print("\n✅ No non-important files found!")
    
    print(f"\n" + "="*80)
    print("✅ IMPORTANT FILES (KEPT - ALL OUTPUTS + CORE MODEL)")
    print("="*80)
    
    if important:
        print(f"\n✅ IMPORTANT FILES ({len(important)} files):")
        print("-" * 60)
        
        categories = {}
        for file_path, reason in important:
            category = reason.split('(')[0].strip()
            if category not in categories:
                categories[category] = []
            categories[category].append(file_path)
        
        for category, files in sorted(categories.items()):
            print(f"\n📁 {category}:")
            for file_path in sorted(files):
                print(f"   ✅ {file_path}")
    else:
        print("\n❌ No important files found!")
    
    if uncategorized:
        print(f"\n" + "="*80)
        print("❓ UNCATEGORIZED FILES")
        print("="*80)
        print(f"\n❓ UNCATEGORIZED FILES ({len(uncategorized)} files):")
        print("-" * 60)
        for file_path in sorted(uncategorized):
            print(f"   ❓ {file_path}")
    
    # Save analysis to file
    analysis_report = f"""
# HMM MODEL FILE IMPORTANCE ANALYSIS

## SUMMARY
- Total files: {len(all_files)}
- Important files: {len(important)}
- Non-important files: {len(non_important)}
- Uncategorized files: {len(uncategorized)}

## FILES THAT ARE NOT IMPORTANT TO HMM MODEL

These files can be safely removed without affecting the HMM model functionality:

"""
    
    if non_important:
        categories = {}
        for file_path, reason in non_important:
            category = reason.split('(')[0].strip()
            if category not in categories:
                categories[category] = []
            categories[category].append((file_path, reason))
        
        for category, files in sorted(categories.items()):
            analysis_report += f"\n### {category}\n"
            for file_path, reason in files:
                analysis_report += f"- `{file_path}` - {reason}\n"
    
    analysis_report += f"""

## IMPORTANT FILES (KEPT)

All output files, trained models, and core components are kept:

"""
    
    if important:
        categories = {}
        for file_path, reason in important:
            category = reason.split('(')[0].strip()
            if category not in categories:
                categories[category] = []
            categories[category].append((file_path, reason))
        
        for category, files in sorted(categories.items()):
            analysis_report += f"\n### {category}\n"
            for file_path, reason in files:
                analysis_report += f"- `{file_path}` - {reason}\n"
    
    if uncategorized:
        analysis_report += f"""

## UNCATEGORIZED FILES

These files need manual review:

"""
        for file_path in sorted(uncategorized):
            analysis_report += f"- `{file_path}`\n"
    
    # Save report
    with open('hmm_file_importance_analysis.txt', 'w', encoding='utf-8') as f:
        f.write(analysis_report)
    
    print(f"\n📁 Detailed analysis saved to 'hmm_file_importance_analysis.txt'")
    
    return important, non_important, uncategorized

if __name__ == "__main__":
    analyze_file_importance()
