#!/usr/bin/env python3
"""
Iris Dataset Examination

This program examines the different components of the Iris dataset,
a classic dataset in machine learning containing measurements for 150 Iris flowers
from three different species: Iris setosa, Iris versicolor, and Iris virginica.

Dataset Components:
- Features: sepal length, sepal width, petal length, petal width
- Target: species labels (0: setosa, 1: versicolor, 2: virginica)
"""

"""
Dependencies required:
    pip install scikit-learn numpy matplotlib seaborn

If you encounter import errors, install missing packages:
    pip install scikit-learn numpy matplotlib seaborn
"""

import sys

# Check for required dependencies
try:
    import numpy as np
    from sklearn.datasets import load_iris
    import warnings
    warnings.filterwarnings('ignore')
    
    # Optional dependencies for visualization
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        HAS_PLOTTING = True
    except ImportError:
        HAS_PLOTTING = False
        print("Warning: matplotlib/seaborn not available. Plotting will be disabled.")
        print("Install with: pip install matplotlib seaborn")
        
except ImportError as e:
    print("Error: Required dependencies not found!")
    print(f"Missing: {e}")
    print("\nPlease install required packages:")
    print("  pip install scikit-learn numpy matplotlib seaborn")
    sys.exit(1)


def examine_iris_dataset():
    """
    Load and examine the Iris dataset components.
    """
    print("="*80)
    print("IRIS DATASET EXAMINATION")
    print("="*80)
    print()
    
    # Load the Iris dataset
    print("Loading the Iris dataset...")
    iris = load_iris()
    print("Dataset loaded successfully!\n")
    
    # Access the features (sepal length, sepal width, petal length, petal width)
    X = iris.data
    
    # Access the target variable (species: 0 for setosa, 1 for versicolor, 2 for virginica)
    y = iris.target
    
    # Access the feature names
    feature_names = iris.feature_names
    
    # Access the target names (species names)
    target_names = iris.target_names
    
    # Print dataset overview
    print("="*80)
    print("DATASET OVERVIEW")
    print("="*80)
    print(f"Total number of samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Number of classes: {len(target_names)}")
    print(f"Classes: {', '.join(target_names)}")
    print()
    
    # Print feature names
    print("="*80)
    print("FEATURE NAMES")
    print("="*80)
    for i, name in enumerate(feature_names, 1):
        print(f"{i}. {name}")
    print()
    
    # Print target names
    print("="*80)
    print("TARGET NAMES (Species)")
    print("="*80)
    for i, name in enumerate(target_names):
        print(f"Label {i}: {name}")
    print()
    
    # Display first few samples of features
    print("="*80)
    print("FEATURES (X) - First 5 samples")
    print("="*80)
    print("Sample |", " | ".join([f"{name:>15}" for name in feature_names]))
    print("-" * 80)
    for i in range(5):
        print(f"  {i+1:2d}   |", " | ".join([f"{val:>15.2f}" for val in X[i]]))
    print()
    
    # Display first few samples of target
    print("="*80)
    print("TARGET (y) - First 5 samples")
    print("="*80)
    print("Sample | Label | Species Name")
    print("-" * 40)
    for i in range(5):
        print(f"  {i+1:2d}   |   {y[i]}   | {target_names[y[i]]}")
    print()
    
    # Statistical summary of features
    print("="*80)
    print("STATISTICAL SUMMARY OF FEATURES")
    print("="*80)
    print(f"{'Feature':<25} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print("-" * 80)
    for i, name in enumerate(feature_names):
        mean_val = np.mean(X[:, i])
        std_val = np.std(X[:, i])
        min_val = np.min(X[:, i])
        max_val = np.max(X[:, i])
        print(f"{name:<25} {mean_val:>10.2f} {std_val:>10.2f} {min_val:>10.2f} {max_val:>10.2f}")
    print()
    
    # Class distribution
    print("="*80)
    print("CLASS DISTRIBUTION")
    print("="*80)
    unique, counts = np.unique(y, return_counts=True)
    print(f"{'Species':<20} {'Label':<10} {'Count':<10} {'Percentage':<10}")
    print("-" * 60)
    for label, count in zip(unique, counts):
        percentage = (count / len(y)) * 100
        print(f"{target_names[label]:<20} {label:<10} {count:<10} {percentage:>6.2f}%")
    print()
    
    # Display samples for each class
    print("="*80)
    print("SAMPLE DATA FOR EACH CLASS")
    print("="*80)
    for label in range(len(target_names)):
        print(f"\n{target_names[label].upper()} (Label {label}):")
        print("-" * 80)
        # Find indices where this class appears
        class_indices = np.where(y == label)[0][:3]  # First 3 samples
        print("Sample |", " | ".join([f"{name:>15}" for name in feature_names]), "| Species")
        print("-" * 80)
        for idx in class_indices:
            print(f"  {idx+1:2d}   |", " | ".join([f"{val:>15.2f}" for val in X[idx]]), 
                  f"| {target_names[y[idx]]}")
    print()
    
    # Feature ranges by class
    print("="*80)
    print("FEATURE RANGES BY CLASS")
    print("="*80)
    for label in range(len(target_names)):
        print(f"\n{target_names[label].upper()} (Label {label}):")
        class_data = X[y == label]
        print(f"{'Feature':<25} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print("-" * 80)
        for i, name in enumerate(feature_names):
            mean_val = np.mean(class_data[:, i])
            std_val = np.std(class_data[:, i])
            min_val = np.min(class_data[:, i])
            max_val = np.max(class_data[:, i])
            print(f"{name:<25} {mean_val:>10.2f} {std_val:>10.2f} {min_val:>10.2f} {max_val:>10.2f}")
    print()
    
    # Create visualizations if plotting libraries are available
    if HAS_PLOTTING:
        create_visualizations(X, y, feature_names, target_names)
    
    print("="*80)
    print("EXAMINATION COMPLETE")
    print("="*80)


def create_visualizations(X, y, feature_names, target_names):
    """
    Create visualizations of the Iris dataset.
    
    Args:
        X: Feature data
        y: Target labels
        feature_names: Names of features
        target_names: Names of target classes
    """
    print("="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    try:
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        
        # Create a figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Iris Dataset - Feature Distributions by Species', fontsize=16, fontweight='bold')
        
        # Plot each feature
        for i, (ax, feature_name) in enumerate(zip(axes.flat, feature_names)):
            for label in range(len(target_names)):
                class_data = X[y == label, i]
                ax.hist(class_data, alpha=0.7, label=target_names[label], bins=15)
            
            ax.set_xlabel(feature_name)
            ax.set_ylabel('Frequency')
            ax.set_title(f'Distribution of {feature_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('iris_feature_distributions.png', dpi=150, bbox_inches='tight')
        print("Saved: iris_feature_distributions.png")
        
        # Create pair plot
        print("Creating pair plot...")
        iris_df = sns.load_dataset('iris')  # Load iris dataset as DataFrame for easier plotting
        pair_plot = sns.pairplot(iris_df, hue='species', diag_kind='hist', height=2.5)
        pair_plot.fig.suptitle('Iris Dataset - Pair Plot', y=1.02, fontsize=14, fontweight='bold')
        plt.savefig('iris_pair_plot.png', dpi=150, bbox_inches='tight')
        print("Saved: iris_pair_plot.png")
        
        # Create box plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Iris Dataset - Box Plots by Species', fontsize=16, fontweight='bold')
        
        for i, (ax, feature_name) in enumerate(zip(axes.flat, feature_names)):
            data_to_plot = [X[y == label, i] for label in range(len(target_names))]
            bp = ax.boxplot(data_to_plot, labels=target_names, patch_artist=True)
            
            # Color the boxes
            colors = ['lightblue', 'lightgreen', 'lightcoral']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
            
            ax.set_ylabel(feature_name)
            ax.set_title(f'Box Plot of {feature_name}')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('iris_box_plots.png', dpi=150, bbox_inches='tight')
        print("Saved: iris_box_plots.png")
        
        print("\nAll visualizations saved successfully!")
        print("Note: Plots may not display automatically. Check the saved PNG files.")
        
    except Exception as e:
        print(f"Error creating visualizations: {e}")
        print("Continuing without visualizations...")


def main():
    """
    Main function to run the Iris dataset examination.
    """
    examine_iris_dataset()


if __name__ == "__main__":
    main()

