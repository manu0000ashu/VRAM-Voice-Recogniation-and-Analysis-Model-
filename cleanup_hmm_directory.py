import os
import shutil

def cleanup_hmm_directory():
    """Clean up non-important files from HMM directory"""
    
    print("="*80)
    print("🗑️ HMM DIRECTORY CLEANUP - REMOVING NON-IMPORTANT FILES")
    print("="*80)
    
    # List of non-important files to remove
    files_to_remove = [
        # Cache files
        '__pycache__/',
        
        # Experimental/Development files
        'siamese_test_env.py',
        'scalable_siamese_verifier.py',
        'self_learning_verifier.py',
        'ultra_high_accuracy_verifier.py',
        
        # Old/Deprecated versions
        'speaker_verifier.py',
        'optimized_verifier.py',
        'advanced_speaker_verifier.py',
        'improved_speaker_verifier.py',
        'ultimate_speaker_verifier.py',
        'next_gen_verifier.py',
        
        # Evaluation scripts (can be regenerated)
        'evaluate_speaker_verification.py',
        'evaluate_advanced_verifier.py',
        'evaluate_improved_verifier.py',
        'evaluate_ultimate_verifier.py',
        'evaluate_next_gen_verifier.py',
        'final_siamese_evaluation.py',
        
        # Utility scripts
        'create_speaker_pairs.py',
        'create_speaker_pairs_large.py',
        'model_comparison.py',
        'play_speaker_pairs.py',
    ]
    
    hmm_dir = '/Users/ashirwadbhardwaj/VCAS/HMM'
    removed_files = []
    failed_removals = []
    
    print(f"\n🗑️ STARTING CLEANUP...")
    print(f"📁 Directory: {hmm_dir}")
    print(f"📋 Files to remove: {len(files_to_remove)}")
    
    for file_path in files_to_remove:
        full_path = os.path.join(hmm_dir, file_path)
        
        try:
            if os.path.exists(full_path):
                if os.path.isdir(full_path):
                    # Remove directory and all contents
                    shutil.rmtree(full_path)
                    print(f"   🗑️  REMOVED DIRECTORY: {file_path}")
                else:
                    # Remove file
                    os.remove(full_path)
                    print(f"   🗑️  REMOVED FILE: {file_path}")
                
                removed_files.append(file_path)
            else:
                print(f"   ⚠️  NOT FOUND: {file_path}")
                
        except Exception as e:
            print(f"   ❌ FAILED TO REMOVE {file_path}: {str(e)}")
            failed_removals.append((file_path, str(e)))
    
    # Summary
    print(f"\n" + "="*80)
    print("📊 CLEANUP SUMMARY")
    print("="*80)
    print(f"✅ Successfully removed: {len(removed_files)} files/directories")
    print(f"❌ Failed to remove: {len(failed_removals)} files/directories")
    
    if removed_files:
        print(f"\n✅ REMOVED FILES:")
        for file_path in removed_files:
            print(f"   • {file_path}")
    
    if failed_removals:
        print(f"\n❌ FAILED REMOVALS:")
        for file_path, error in failed_removals:
            print(f"   • {file_path} - {error}")
    
    # Show remaining important files
    print(f"\n" + "="*80)
    print("✅ IMPORTANT FILES PRESERVED")
    print("="*80)
    
    important_patterns = [
        '*.pkl',      # Trained models
        '*.joblib',   # Model files
        '*.csv',      # Results and metrics
        '*.png',      # Visualizations
        '*.txt',      # Research papers
        '*.md',       # Documentation
        'hmm_model.py',      # Core model
        'audio_processor.py', # Audio processing
        'fast_audio_test.py', # Testing tools
        'quick_audio_test.py',
        'manual_audio_tester.py',
        'achievement_summary.py',
        'comprehensive_research_paper.py',
        'technical_architecture_analysis.py',
        'epoch_progress_analysis.py',
        'audio input/',       # Audio files
    ]
    
    remaining_files = []
    
    for root, dirs, files in os.walk(hmm_dir):
        for file in files:
            file_path = os.path.join(root, file)
            rel_path = os.path.relpath(file_path, hmm_dir)
            
            # Check if file matches important patterns
            is_important = False
            for pattern in important_patterns:
                if pattern.endswith('/'):
                    # Directory pattern
                    if rel_path.startswith(pattern):
                        is_important = True
                        break
                elif '*' in pattern:
                    # Wildcard pattern
                    import fnmatch
                    if fnmatch.fnmatch(file, pattern):
                        is_important = True
                        break
                else:
                    # Exact match
                    if file == pattern or rel_path == pattern:
                        is_important = True
                        break
            
            if is_important:
                remaining_files.append(rel_path)
    
    print(f"✅ Remaining important files: {len(remaining_files)}")
    
    # Categorize remaining files
    categories = {
        '🧠 Trained Models': [],
        '📊 Results & Metrics': [],
        '📈 Visualizations': [],
        '📚 Documentation': [],
        '🏗️ Core Model': [],
        '🧪 Testing Tools': [],
        '🎵 Audio Files': [],
        '🔧 Analysis Tools': [],
    }
    
    for file_path in remaining_files:
        if file_path.endswith(('.pkl', '.joblib')):
            categories['🧠 Trained Models'].append(file_path)
        elif file_path.endswith('.csv'):
            categories['📊 Results & Metrics'].append(file_path)
        elif file_path.endswith('.png'):
            categories['📈 Visualizations'].append(file_path)
        elif file_path.endswith(('.txt', '.md')):
            categories['📚 Documentation'].append(file_path)
        elif file_path in ['hmm_model.py', 'audio_processor.py']:
            categories['🏗️ Core Model'].append(file_path)
        elif file_path.endswith(('_test.py', 'tester.py')):
            categories['🧪 Testing Tools'].append(file_path)
        elif file_path.startswith('audio input'):
            categories['🎵 Audio Files'].append(file_path)
        elif file_path.endswith(('.py',)):
            categories['🔧 Analysis Tools'].append(file_path)
    
    for category, files in categories.items():
        if files:
            print(f"\n{category} ({len(files)} files):")
            for file_path in sorted(files):
                print(f"   ✅ {file_path}")
    
    # Save cleanup report
    report = f"""
# HMM Directory Cleanup Report

## Cleanup Summary
- **Date:** {os.popen('date').read().strip()}
- **Directory:** {hmm_dir}
- **Files Removed:** {len(removed_files)}
- **Files Failed:** {len(failed_removals)}
- **Important Files Preserved:** {len(remaining_files)}

## Removed Files
{chr(10).join([f"- {file}" for file in removed_files])}

## Failed Removals
{chr(10).join([f"- {file}: {error}" for file, error in failed_removals]) if failed_removals else "None"}

## Preserved Important Files
{chr(10).join([f"- {file}" for file in remaining_files])}

## Space Saved
Approximately {len(removed_files)} files removed from HMM directory.
All important outputs, models, and core functionality preserved.
"""
    
    with open('hmm_cleanup_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n📁 Cleanup report saved to 'hmm_cleanup_report.txt'")
    print(f"🎉 HMM directory cleanup completed!")
    
    return len(removed_files), len(failed_removals)

if __name__ == "__main__":
    cleanup_hmm_directory()
