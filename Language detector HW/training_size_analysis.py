#!/usr/bin/env python

import os
import random
import matplotlib.pyplot as plt
import numpy as np
from language_detector import create_model, predict, preprocess

def get_training_files():
    """Get list of available training files."""
    en_files = [f for f in os.listdir("data/train/en") if f.endswith('.txt') and f != 'all_en.txt']
    es_files = [f for f in os.listdir("data/train/es") if f.endswith('.txt') and f != 'all_es.txt']
    return sorted(en_files), sorted(es_files)

def create_combined_training_file(file_list, output_path, language):
    """Create a combined training file from multiple files."""
    with open(output_path, 'w', encoding='utf8') as outfile:
        for filename in file_list:
            filepath = f"data/train/{language}/{filename}"
            with open(filepath, 'r', encoding='utf8') as infile:
                outfile.write(infile.read())
                outfile.write('\n')

def evaluate_model_accuracy(model_en, model_es, test_folder, max_tokens=None):
    """Evaluate model accuracy on test data."""
    # Test English documents
    folder_en = os.path.join(test_folder, "en")
    correct_en = 0
    total_en = 0
    
    for f in os.listdir(folder_en):
        f_path = os.path.join(folder_en, f)
        prediction = predict(f_path, model_en, model_es, max_tokens)
        if prediction == "English":
            correct_en += 1
        total_en += 1
    
    # Test Spanish documents
    folder_es = os.path.join(test_folder, "es")
    correct_es = 0
    total_es = 0
    
    for f in os.listdir(folder_es):
        f_path = os.path.join(folder_es, f)
        prediction = predict(f_path, model_en, model_es, max_tokens)
        if prediction == "Spanish":
            correct_es += 1
        total_es += 1
    
    total_correct = correct_en + correct_es
    total_docs = total_en + total_es
    overall_accuracy = total_correct / total_docs if total_docs > 0 else 0
    
    return {
        'overall_accuracy': overall_accuracy,
        'en_accuracy': correct_en / total_en if total_en > 0 else 0,
        'es_accuracy': correct_es / total_es if total_es > 0 else 0,
        'total_correct': total_correct,
        'total_docs': total_docs
    }

def analyze_training_size_effect():
    """Analyze how training data size affects prediction accuracy."""
    print("Analyzing training data size effects...")
    
    # Get available training files
    en_files, es_files = get_training_files()
    print(f"Available English files: {en_files}")
    print(f"Available Spanish files: {es_files}")
    
    # Test different training sizes
    training_sizes = [1, 2, 3, 4, 5, 6]  # Number of files to use
    results = []
    
    for size in training_sizes:
        if size > len(en_files) or size > len(es_files):
            break
            
        print(f"\nTesting with {size} training files...")
        
        # Select random subset of files
        selected_en = random.sample(en_files, size)
        selected_es = random.sample(es_files, size)
        
        # Create temporary combined training files
        temp_en_file = f"temp_en_{size}.txt"
        temp_es_file = f"temp_es_{size}.txt"
        
        create_combined_training_file(selected_en, temp_en_file, "en")
        create_combined_training_file(selected_es, temp_es_file, "es")
        
        # Create models
        model_en = create_model(temp_en_file)
        model_es = create_model(temp_es_file)
        
        # Test with different token limits
        for token_limit in [None, 200, 1000]:
            accuracy = evaluate_model_accuracy(model_en, model_es, "data/test", token_limit)
            
            results.append({
                'training_size': size,
                'token_limit': token_limit if token_limit else 'full',
                'overall_accuracy': accuracy['overall_accuracy'],
                'en_accuracy': accuracy['en_accuracy'],
                'es_accuracy': accuracy['es_accuracy'],
                'files_en': selected_en,
                'files_es': selected_es
            })
        
        # Clean up temporary files
        os.remove(temp_en_file)
        os.remove(temp_es_file)
    
    return results

def create_visualizations(results):
    """Create graphs showing training size effects."""
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Effect of Training Data Size on Language Detection Accuracy', fontsize=16, fontweight='bold')
    
    # 1. Overall Accuracy vs Training Size
    ax1 = axes[0, 0]
    token_limits = ['full', 200, 1000]
    colors = ['blue', 'red', 'green']
    markers = ['o', 's', '^']
    
    for i, token_limit in enumerate(token_limits):
        data = [r for r in results if r['token_limit'] == token_limit]
        sizes = [r['training_size'] for r in data]
        accuracies = [r['overall_accuracy'] for r in data]
        
        ax1.plot(sizes, accuracies, marker=markers[i], color=colors[i], 
                label=f'Token limit: {token_limit}', linewidth=2, markersize=8)
    
    ax1.set_xlabel('Number of Training Files', fontsize=12)
    ax1.set_ylabel('Overall Accuracy', fontsize=12)
    ax1.set_title('Learning Curve: Overall Accuracy vs Training Size', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.5, 1.05)
    ax1.set_xlim(0.5, 6.5)
    
    # Add horizontal line at 90% accuracy
    ax1.axhline(y=0.9, color='gray', linestyle='--', alpha=0.7, label='90% threshold')
    
    # 2. Per-Language Accuracy vs Training Size
    ax2 = axes[0, 1]
    
    # Use full token data for this plot
    full_data = [r for r in results if r['token_limit'] == 'full']
    sizes = [r['training_size'] for r in full_data]
    en_acc = [r['en_accuracy'] for r in full_data]
    es_acc = [r['es_accuracy'] for r in full_data]
    
    ax2.plot(sizes, en_acc, 'o-', color='blue', label='English', linewidth=2, markersize=8)
    ax2.plot(sizes, es_acc, 's-', color='red', label='Spanish', linewidth=2, markersize=8)
    
    ax2.set_xlabel('Number of Training Files', fontsize=12)
    ax2.set_ylabel('Per-Language Accuracy', fontsize=12)
    ax2.set_title('English vs Spanish Accuracy vs Training Size', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.5, 1.05)
    ax2.set_xlim(0.5, 6.5)
    
    # 3. Accuracy Distribution (Box Plot)
    ax3 = axes[1, 0]
    
    # Group results by training size
    size_groups = {}
    for r in results:
        size = r['training_size']
        if size not in size_groups:
            size_groups[size] = []
        size_groups[size].append(r['overall_accuracy'])
    
    sizes = sorted(size_groups.keys())
    accuracy_groups = [size_groups[size] for size in sizes]
    
    bp = ax3.boxplot(accuracy_groups, labels=sizes, patch_artist=True)
    colors_box = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink', 'lightgray']
    for patch, color in zip(bp['boxes'], colors_box[:len(bp['boxes'])]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax3.set_xlabel('Number of Training Files', fontsize=12)
    ax3.set_ylabel('Overall Accuracy Distribution', fontsize=12)
    ax3.set_title('Accuracy Distribution by Training Size', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Learning Curve with Error Bars
    ax4 = axes[1, 1]
    
    # Calculate mean and std for each training size
    mean_acc = []
    std_acc = []
    for size in sizes:
        accs = size_groups[size]
        mean_acc.append(np.mean(accs))
        std_acc.append(np.std(accs))
    
    ax4.errorbar(sizes, mean_acc, yerr=std_acc, fmt='o-', 
                color='purple', linewidth=2, markersize=8, capsize=5, capthick=2)
    ax4.fill_between(sizes, 
                    [m-s for m, s in zip(mean_acc, std_acc)],
                    [m+s for m, s in zip(mean_acc, std_acc)],
                    alpha=0.3, color='purple')
    
    ax4.set_xlabel('Number of Training Files', fontsize=12)
    ax4.set_ylabel('Mean Overall Accuracy ± Std Dev', fontsize=12)
    ax4.set_title('Learning Curve with Error Bars', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0.5, 1.05)
    ax4.set_xlim(0.5, 6.5)
    
    plt.tight_layout()
    plt.savefig('training_size_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def print_analysis_summary(results):
    """Print summary of analysis results."""
    print("\n" + "="*80)
    print("TRAINING SIZE ANALYSIS SUMMARY")
    print("="*80)
    
    # Group by training size
    by_size = {}
    for r in results:
        size = r['training_size']
        if size not in by_size:
            by_size[size] = []
        by_size[size].append(r)
    
    print(f"{'Size':<6} {'Token Limit':<12} {'Overall':<8} {'English':<8} {'Spanish':<8}")
    print("-" * 60)
    
    for size in sorted(by_size.keys()):
        for r in by_size[size]:
            print(f"{size:<6} {str(r['token_limit']):<12} "
                  f"{r['overall_accuracy']:<8.3f} {r['en_accuracy']:<8.3f} {r['es_accuracy']:<8.3f}")
    
    # Find minimum training size for good performance
    print(f"\n{'='*80}")
    print("KEY FINDINGS:")
    print(f"{'='*80}")
    
    # Analyze full token results
    full_results = [r for r in results if r['token_limit'] == 'full']
    min_size_90 = min([r['training_size'] for r in full_results if r['overall_accuracy'] >= 0.90])
    min_size_95 = min([r['training_size'] for r in full_results if r['overall_accuracy'] >= 0.95])
    min_size_100 = min([r['training_size'] for r in full_results if r['overall_accuracy'] >= 1.00])
    
    print(f"• Minimum training files for 90% accuracy: {min_size_90}")
    print(f"• Minimum training files for 95% accuracy: {min_size_95}")
    print(f"• Minimum training files for 100% accuracy: {min_size_100}")
    
    # Analyze with limited tokens
    limited_results = [r for r in results if r['token_limit'] == 200]
    if limited_results:
        min_size_limited = min([r['training_size'] for r in limited_results if r['overall_accuracy'] >= 0.90])
        print(f"• Minimum training files for 90% accuracy (200 tokens): {min_size_limited}")

if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    
    # Run analysis
    results = analyze_training_size_effect()
    
    # Print summary
    print_analysis_summary(results)
    
    # Create visualizations
    fig = create_visualizations(results)
    print(f"\nGraphs saved as 'training_size_analysis.png'")
    print(f"\nGraph interpretation:")
    print(f"• Top-left: Learning curves show how accuracy improves with more training data")
    print(f"• Top-right: English vs Spanish accuracy comparison")
    print(f"• Bottom-left: Box plots show accuracy distribution and consistency")
    print(f"• Bottom-right: Error bars show statistical confidence in results")
