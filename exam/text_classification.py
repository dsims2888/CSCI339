#!/usr/bin/env python3
"""
Text Classification using Scikit-Learn

This program performs document classification on the 20 Newsgroups dataset,
categorizing newsgroup posts into different topics.

Classification Task: Multi-class document classification
- Goal: Classify newsgroup posts into one of several categories (e.g., sports, computers, religion, etc.)
- This is a supervised learning problem where we learn to predict document categories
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
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.pipeline import Pipeline
    from typing import Tuple, List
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


def load_dataset(categories: List[str] = None, subset: str = 'train'):
    """
    Load the 20 Newsgroups dataset.
    
    Args:
        categories: List of category names to include. If None, uses all categories.
        subset: 'train', 'test', or 'all'
        
    Returns:
        Dataset with texts and labels
    """
    print(f"Loading 20 Newsgroups dataset ({subset})...")
    print(f"Categories: {categories if categories else 'All categories'}")
    
    # Remove headers, footers, and quotes to get cleaner text
    newsgroups = fetch_20newsgroups(
        subset=subset,
        categories=categories,
        remove=('headers', 'footers', 'quotes'),
        shuffle=True,
        random_state=42
    )
    
    print(f"Loaded {len(newsgroups.data)} documents")
    print(f"Number of categories: {len(newsgroups.target_names)}")
    print(f"Categories: {newsgroups.target_names}\n")
    
    return newsgroups


def preprocess_and_vectorize(texts_train: List[str], texts_test: List[str], 
                            max_features: int = 5000, min_df: int = 2, 
                            max_df: float = 0.95) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """
    Preprocess texts and convert to TF-IDF feature vectors.
    
    Args:
        texts_train: Training text documents
        texts_test: Test text documents
        max_features: Maximum number of features (vocabulary size)
        min_df: Minimum document frequency (ignore terms that appear in < min_df documents)
        max_df: Maximum document frequency (ignore terms that appear in > max_df% documents)
        
    Returns:
        Tuple of (train_features, test_features, vectorizer)
    """
    print("Preprocessing and vectorizing text...")
    print(f"  Max features: {max_features}")
    print(f"  Min document frequency: {min_df}")
    print(f"  Max document frequency: {max_df}")
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        stop_words='english',  # Remove common English stop words
        lowercase=True,
        ngram_range=(1, 2)  # Use unigrams and bigrams
    )
    
    # Fit on training data and transform both train and test
    train_features = vectorizer.fit_transform(texts_train)
    test_features = vectorizer.transform(texts_test)
    
    print(f"  Training features shape: {train_features.shape}")
    print(f"  Test features shape: {test_features.shape}")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}\n")
    
    return train_features, test_features, vectorizer


def train_and_evaluate_classifier(classifier, X_train, y_train, X_test, y_test, 
                                  classifier_name: str, target_names: List[str]):
    """
    Train a classifier and evaluate its performance.
    
    Args:
        classifier: The classifier to train
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        classifier_name: Name of the classifier for display
        target_names: Names of the target classes
        
    Returns:
        Tuple of (trained_classifier, accuracy_score, predictions)
    """
    print(f"\n{'='*80}")
    print(f"Training and Evaluating: {classifier_name}")
    print(f"{'='*80}")
    
    # Train the classifier
    print("Training classifier...")
    classifier.fit(X_train, y_train)
    print("Training complete!")
    
    # Make predictions
    print("Making predictions...")
    y_pred = classifier.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Perform cross-validation on training set
    print("\nPerforming 5-fold cross-validation on training set...")
    cv_scores = cross_val_score(classifier, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Detailed classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    return classifier, accuracy, y_pred


def compare_classifiers(classifiers: dict, X_train, y_train, X_test, y_test, 
                       target_names: List[str]):
    """
    Train and compare multiple classifiers.
    
    Args:
        classifiers: Dictionary of {name: classifier_object}
        X_train, y_train: Training data
        X_test, y_test: Test data
        target_names: Names of target classes
        
    Returns:
        Dictionary of results
    """
    results = {}
    
    for name, clf in classifiers.items():
        clf_trained, accuracy, predictions = train_and_evaluate_classifier(
            clf, X_train, y_train, X_test, y_test, name, target_names
        )
        results[name] = {
            'classifier': clf_trained,
            'accuracy': accuracy,
            'predictions': predictions
        }
    
    # Print comparison
    print(f"\n{'='*80}")
    print("CLASSIFIER COMPARISON")
    print(f"{'='*80}")
    print(f"{'Classifier':<30} {'Accuracy':<15}")
    print("-" * 80)
    for name, result in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        print(f"{name:<30} {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
    
    return results


def plot_confusion_matrix(y_true, y_pred, target_names: List[str], 
                          classifier_name: str, save_path: str = None):
    """
    Plot and display confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Names of classes
        classifier_name: Name of classifier
        save_path: Optional path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Check if plotting libraries are available
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        has_plotting = True
    except ImportError:
        has_plotting = False
    
    # Print confusion matrix as text if plotting is not available
    if not has_plotting:
        print(f"\nConfusion Matrix for {classifier_name}:")
        print("=" * 80)
        print(f"{'':<20}", end="")
        for name in target_names:
            print(f"{name[:10]:<12}", end="")
        print()
        print("-" * 80)
        for i, row in enumerate(cm):
            print(f"{target_names[i][:18]:<20}", end="")
            for val in row:
                print(f"{val:<12}", end="")
            print()
        return
    
    # Plot if matplotlib/seaborn are available
    if has_plotting:
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=target_names, yticklabels=target_names)
        plt.title(f'Confusion Matrix - {classifier_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Confusion matrix saved to {save_path}")
        
        try:
            plt.show()
        except:
            print("Note: Could not display plot. It may have been saved to file.")


def explain_algorithm_choice():
    """
    Explain the choice of machine learning algorithms.
    """
    print("\n" + "="*80)
    print("ALGORITHM SELECTION RATIONALE")
    print("="*80)
    
    explanations = {
        "Multinomial Naive Bayes": """
        Why Multinomial Naive Bayes?
        • Excellent for text classification tasks
        • Fast training and prediction (O(n) complexity)
        • Works well with high-dimensional sparse data (like TF-IDF vectors)
        • Probabilistic approach provides class probabilities
        • Assumes feature independence (bag-of-words assumption fits this)
        • Less prone to overfitting with small datasets
        • Baseline algorithm for text classification
        
        Best for: Text classification, spam detection, document categorization
        """,
        
        "Support Vector Machine (SVM)": """
        Why Support Vector Machine?
        • Strong performance on high-dimensional data
        • Effective with sparse feature vectors (TF-IDF)
        • Finds optimal decision boundary (maximizes margin)
        • Can handle non-linear relationships with kernel trick
        • Good generalization ability
        • Less sensitive to irrelevant features
        
        Best for: Text classification, when you need high accuracy
        Trade-off: Slower training than Naive Bayes, especially with large datasets
        """,
        
        "Logistic Regression": """
        Why Logistic Regression?
        • Simple, interpretable model
        • Provides probability estimates for each class
        • Fast training and prediction
        • Works well with high-dimensional sparse data
        • Less prone to overfitting than complex models
        • Can handle multi-class problems (multinomial)
        • Feature coefficients can be interpreted
        
        Best for: When you need interpretability and good performance
        """,
        
        "Random Forest": """
        Why Random Forest?
        • Ensemble method (combines multiple decision trees)
        • Handles non-linear relationships well
        • Provides feature importance scores
        • Less prone to overfitting than single decision trees
        • Can handle high-dimensional data
        • Robust to outliers
        
        Best for: When you want feature importance and good performance
        Trade-off: Slower than linear models, less interpretable than single trees
        """
    }
    
    for algorithm, explanation in explanations.items():
        print(f"\n{algorithm}:")
        print(explanation)


def main():
    """
    Main function to run the classification pipeline.
    """
    print("="*80)
    print("TEXT CLASSIFICATION WITH SCIKIT-LEARN")
    print("="*80)
    print("\nClassification Task: Multi-class Document Classification")
    print("Dataset: 20 Newsgroups")
    print("Goal: Classify newsgroup posts into topic categories\n")
    
    # Load dataset - using a subset of categories for faster execution
    # You can set categories=None to use all 20 categories
    selected_categories = [
        'rec.sport.baseball',
        'rec.sport.hockey',
        'sci.med',
        'sci.space',
        'comp.graphics',
        'comp.windows.x'
    ]
    
    # Load training and test data
    newsgroups_train = load_dataset(categories=selected_categories, subset='train')
    newsgroups_test = load_dataset(categories=selected_categories, subset='test')
    
    # Preprocess and vectorize
    X_train, X_test, vectorizer = preprocess_and_vectorize(
        newsgroups_train.data,
        newsgroups_test.data,
        max_features=5000,
        min_df=2,
        max_df=0.95
    )
    
    y_train = newsgroups_train.target
    y_test = newsgroups_test.target
    
    # Define classifiers to compare
    classifiers = {
        'Multinomial Naive Bayes': MultinomialNB(alpha=1.0),
        'SVM (Linear)': SVC(kernel='linear', C=1.0, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, 
                                                   multi_class='multinomial', solver='lbfgs'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, 
                                                n_jobs=-1, max_depth=20)
    }
    
    # Train and compare classifiers
    results = compare_classifiers(
        classifiers,
        X_train, y_train,
        X_test, y_test,
        newsgroups_train.target_names
    )
    
    # Get the best classifier
    best_classifier_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_classifier = results[best_classifier_name]['classifier']
    
    print(f"\n{'='*80}")
    print(f"BEST CLASSIFIER: {best_classifier_name}")
    print(f"Accuracy: {results[best_classifier_name]['accuracy']:.4f}")
    print(f"{'='*80}")
    
    # Plot confusion matrix for best classifier
    print(f"\nGenerating confusion matrix for {best_classifier_name}...")
    plot_confusion_matrix(
        y_test,
        results[best_classifier_name]['predictions'],
        newsgroups_train.target_names,
        best_classifier_name,
        save_path='confusion_matrix.png'
    )
    
    # Explain algorithm choices
    explain_algorithm_choice()
    
    # Additional analysis: Feature importance (for Random Forest)
    if 'Random Forest' in results:
        print("\n" + "="*80)
        print("FEATURE IMPORTANCE (Top 20 features - Random Forest)")
        print("="*80)
        rf = results['Random Forest']['classifier']
        feature_names = vectorizer.get_feature_names_out()
        importances = rf.feature_importances_
        top_indices = np.argsort(importances)[-20:][::-1]
        
        print(f"{'Feature':<30} {'Importance':<15}")
        print("-" * 50)
        for idx in top_indices:
            print(f"{feature_names[idx]:<30} {importances[idx]:.6f}")
    
    print("\n" + "="*80)
    print("CLASSIFICATION PIPELINE COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()

