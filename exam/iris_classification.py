#!/usr/bin/env python3
"""
Iris Classification using Logistic Regression and SVM

This program performs classification on the Iris dataset using two different
algorithms: Logistic Regression and Support Vector Machine (SVM).

Classification Task: Multi-class classification
- Goal: Classify Iris flowers into one of three species (setosa, versicolor, virginica)
- Features: sepal length, sepal width, petal length, petal width
- This is a supervised learning problem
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
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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


def load_and_prepare_data(test_size=0.2, random_state=42):
    """
    Load the Iris dataset and split it into training and testing sets.
    
    Args:
        test_size: Proportion of dataset to include in the test split
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_names, target_names)
    """
    print("="*80)
    print("LOADING AND PREPARING DATA")
    print("="*80)
    
    # Load the Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    print(f"Dataset loaded: {len(X)} samples, {X.shape[1]} features")
    print(f"Classes: {', '.join(target_names)}")
    print()
    
    # Split data into training and testing sets
    print(f"Splitting data: {test_size*100}% for testing, {(1-test_size)*100}% for training...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print()
    
    return X_train, X_test, y_train, y_test, feature_names, target_names


def train_and_evaluate_logistic_regression(X_train, y_train, X_test, y_test, 
                                           target_names, max_iter=200):
    """
    Train and evaluate a Logistic Regression classifier.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        target_names: Names of target classes
        max_iter: Maximum number of iterations for convergence
        
    Returns:
        Tuple of (trained_model, accuracy, predictions)
    """
    print("="*80)
    print("LOGISTIC REGRESSION CLASSIFIER")
    print("="*80)
    print()
    
    # Create and train the Logistic Regression model
    print("Creating Logistic Regression model...")
    print(f"  Max iterations: {max_iter}")
    print("  Multi-class: multinomial (softmax)")
    print("  Solver: lbfgs")
    print()
    
    model = LogisticRegression(max_iter=max_iter, random_state=42, 
                               multi_class='multinomial', solver='lbfgs')
    
    print("Training the model...")
    model.fit(X_train, y_train)
    print("Training complete!")
    print()
    
    # Make predictions
    print("Making predictions on test set...")
    y_pred = model.predict(X_test)
    print("Predictions complete!")
    print()
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print()
    
    # Perform cross-validation
    print("Performing 5-fold cross-validation on training set...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print()
    
    # Detailed classification report
    print("Detailed Classification Report:")
    print("-" * 80)
    print(classification_report(y_test, y_pred, target_names=target_names))
    print()
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print("-" * 80)
    print(f"{'':<15}", end="")
    for name in target_names:
        print(f"{name[:10]:<12}", end="")
    print()
    print("-" * 80)
    for i, row in enumerate(cm):
        print(f"{target_names[i][:13]:<15}", end="")
        for val in row:
            print(f"{val:<12}", end="")
        print()
    print()
    
    return model, accuracy, y_pred


def train_and_evaluate_svm(X_train, y_train, X_test, y_test, target_names, 
                           kernel='linear', C=1.0):
    """
    Train and evaluate a Support Vector Machine (SVM) classifier.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        target_names: Names of target classes
        kernel: Type of kernel ('linear', 'rbf', 'poly', etc.)
        C: Regularization parameter
        
    Returns:
        Tuple of (trained_model, accuracy, predictions)
    """
    print("="*80)
    print("SUPPORT VECTOR MACHINE (SVM) CLASSIFIER")
    print("="*80)
    print()
    
    # Create and train the SVM model
    print("Creating SVM model...")
    print(f"  Kernel: {kernel}")
    print(f"  C (regularization parameter): {C}")
    print()
    
    model = SVC(kernel=kernel, C=C, random_state=42)
    
    print("Training the model...")
    model.fit(X_train, y_train)
    print("Training complete!")
    print()
    
    # Make predictions
    print("Making predictions on test set...")
    y_pred = model.predict(X_test)
    print("Predictions complete!")
    print()
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print()
    
    # Perform cross-validation
    print("Performing 5-fold cross-validation on training set...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print()
    
    # Detailed classification report
    print("Detailed Classification Report:")
    print("-" * 80)
    print(classification_report(y_test, y_pred, target_names=target_names))
    print()
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print("-" * 80)
    print(f"{'':<15}", end="")
    for name in target_names:
        print(f"{name[:10]:<12}", end="")
    print()
    print("-" * 80)
    for i, row in enumerate(cm):
        print(f"{target_names[i][:13]:<15}", end="")
        for val in row:
            print(f"{val:<12}", end="")
        print()
    print()
    
    return model, accuracy, y_pred


def plot_confusion_matrices(y_test, y_pred_lr, y_pred_svm, target_names):
    """
    Plot confusion matrices for both classifiers.
    
    Args:
        y_test: True labels
        y_pred_lr: Predictions from Logistic Regression
        y_pred_svm: Predictions from SVM
        target_names: Names of target classes
    """
    if not HAS_PLOTTING:
        print("Plotting libraries not available. Skipping visualization.")
        return
    
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold')
        
        # Logistic Regression confusion matrix
        cm_lr = confusion_matrix(y_test, y_pred_lr)
        sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                    xticklabels=target_names, yticklabels=target_names)
        axes[0].set_title('Logistic Regression')
        axes[0].set_ylabel('True Label')
        axes[0].set_xlabel('Predicted Label')
        
        # SVM confusion matrix
        cm_svm = confusion_matrix(y_test, y_pred_svm)
        sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                    xticklabels=target_names, yticklabels=target_names)
        axes[1].set_title('Support Vector Machine')
        axes[1].set_ylabel('True Label')
        axes[1].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig('iris_confusion_matrices.png', dpi=150, bbox_inches='tight')
        print("Saved: iris_confusion_matrices.png")
        
    except Exception as e:
        print(f"Error creating confusion matrix plots: {e}")


def compare_classifiers(lr_accuracy, svm_accuracy):
    """
    Compare the performance of both classifiers.
    
    Args:
        lr_accuracy: Accuracy of Logistic Regression
        svm_accuracy: Accuracy of SVM
    """
    print("="*80)
    print("CLASSIFIER COMPARISON")
    print("="*80)
    print()
    print(f"{'Classifier':<30} {'Accuracy':<15} {'Percentage':<15}")
    print("-" * 80)
    print(f"{'Logistic Regression':<30} {lr_accuracy:.4f}        {lr_accuracy*100:>6.2f}%")
    print(f"{'Support Vector Machine':<30} {svm_accuracy:.4f}        {svm_accuracy*100:>6.2f}%")
    print()
    
    if abs(lr_accuracy - svm_accuracy) < 0.001:
        print("Both classifiers performed equally well!")
    elif lr_accuracy > svm_accuracy:
        diff = lr_accuracy - svm_accuracy
        print(f"Logistic Regression performed better by {diff:.4f} ({diff*100:.2f}%)")
    else:
        diff = svm_accuracy - lr_accuracy
        print(f"Support Vector Machine performed better by {diff:.4f} ({diff*100:.2f}%)")
    print()


def explain_algorithms():
    """
    Explain the choice of classification algorithms.
    """
    print("="*80)
    print("ALGORITHM EXPLANATION")
    print("="*80)
    print()
    
    print("""
Logistic Regression:
• A linear model used for classification
• Works by finding the best linear decision boundary that separates classes
• Uses the logistic (sigmoid) function to output probabilities
• Fast training and prediction
• Works well with linearly separable data
• Provides probability estimates for each class
• Good interpretability - coefficients can show feature importance
• Suitable for multi-class problems (using multinomial/softmax)

Support Vector Machine (SVM):
• Finds the optimal decision boundary (hyperplane) that maximizes the margin
  between classes
• Uses support vectors (data points closest to the decision boundary)
• Can handle non-linear relationships using kernel functions
• Effective with high-dimensional data
• Good generalization ability
• Linear kernel works well for linearly separable data
• Can be slower than Logistic Regression for large datasets
    """)
    print()


def main():
    """
    Main function to run the classification pipeline.
    """
    print("="*80)
    print("IRIS CLASSIFICATION WITH LOGISTIC REGRESSION AND SVM")
    print("="*80)
    print()
    print("Classification Task: Multi-class classification")
    print("Dataset: Iris (150 samples, 3 classes, 4 features)")
    print("Goal: Classify Iris flowers into species (setosa, versicolor, virginica)")
    print()
    
    # Load and prepare data
    X_train, X_test, y_train, y_test, feature_names, target_names = load_and_prepare_data(
        test_size=0.2, random_state=42
    )
    
    # Train and evaluate Logistic Regression
    lr_model, lr_accuracy, y_pred_lr = train_and_evaluate_logistic_regression(
        X_train, y_train, X_test, y_test, target_names, max_iter=200
    )
    
    # Train and evaluate SVM
    svm_model, svm_accuracy, y_pred_svm = train_and_evaluate_svm(
        X_train, y_train, X_test, y_test, target_names, kernel='linear', C=1.0
    )
    
    # Compare classifiers
    compare_classifiers(lr_accuracy, svm_accuracy)
    
    # Create visualizations
    if HAS_PLOTTING:
        print("Creating confusion matrix visualizations...")
        plot_confusion_matrices(y_test, y_pred_lr, y_pred_svm, target_names)
        print()
    
    # Explain algorithms
    explain_algorithms()
    
    print("="*80)
    print("CLASSIFICATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()

