# Text Classification with Scikit-Learn

## Overview

This program performs **multi-class document classification** on the 20 Newsgroups dataset using various machine learning algorithms from scikit-learn.

## Classification Task

**Task**: Multi-class Document Classification  
**Dataset**: 20 Newsgroups  
**Goal**: Classify newsgroup posts into topic categories (e.g., sports, computers, science, etc.)

The program categorizes text documents into one of several predefined categories. This is a supervised learning problem where the model learns to predict document categories based on training examples.

## Installation

Install required dependencies:

```bash
pip install scikit-learn numpy matplotlib seaborn
```

## Usage

Run the program:

```bash
python3 text_classification.py
```

## What the Program Does

1. **Loads the 20 Newsgroups dataset** - A classic text classification benchmark
2. **Preprocesses text** - Converts documents to TF-IDF feature vectors
3. **Trains multiple classifiers**:
   - Multinomial Naive Bayes
   - Support Vector Machine (SVM)
   - Logistic Regression
   - Random Forest
4. **Evaluates performance** - Compares accuracy and provides detailed metrics
5. **Visualizes results** - Generates confusion matrices and feature importance

## Machine Learning Algorithms Used

### 1. Multinomial Naive Bayes
**Why this algorithm?**
- **Excellent for text classification**: Designed specifically for count-based features
- **Fast and efficient**: O(n) training complexity, very fast prediction
- **Works well with sparse data**: TF-IDF vectors are high-dimensional and sparse
- **Probabilistic**: Provides class probability estimates
- **Baseline algorithm**: Standard starting point for text classification tasks
- **Less prone to overfitting**: Simple model that generalizes well

**Best for**: Text classification, spam detection, document categorization, when you need speed

### 2. Support Vector Machine (SVM)
**Why this algorithm?**
- **Strong performance**: Often achieves high accuracy on text classification
- **Handles high-dimensional data**: Works well with thousands of features (TF-IDF vectors)
- **Optimal decision boundary**: Finds the maximum margin separator
- **Kernel trick**: Can handle non-linear relationships (though linear kernel is often best for text)
- **Good generalization**: Less sensitive to irrelevant features

**Best for**: When you need high accuracy and have computational resources  
**Trade-off**: Slower training than Naive Bayes, especially with large datasets

### 3. Logistic Regression
**Why this algorithm?**
- **Interpretable**: Feature coefficients show which words are important for each class
- **Probabilistic**: Provides probability estimates for each class
- **Fast training**: Efficient optimization algorithms
- **Works with sparse data**: Handles high-dimensional TF-IDF vectors well
- **Multi-class support**: Can handle multiple categories natively
- **Less overfitting**: Regularization helps prevent overfitting

**Best for**: When you need interpretability along with good performance

### 4. Random Forest
**Why this algorithm?**
- **Ensemble method**: Combines multiple decision trees for robust predictions
- **Handles non-linear relationships**: Can capture complex patterns
- **Feature importance**: Provides insights into which features matter most
- **Robust**: Less sensitive to outliers and noise
- **No feature scaling needed**: Works with raw TF-IDF values

**Best for**: When you want feature importance insights and good performance  
**Trade-off**: Slower than linear models, less interpretable than single models

## Algorithm Selection Rationale

For text classification tasks, I chose these algorithms because:

1. **Text data characteristics**:
   - High-dimensional (thousands of features)
   - Sparse (most words don't appear in most documents)
   - Count-based features (TF-IDF)

2. **Algorithm suitability**:
   - All four algorithms handle high-dimensional sparse data well
   - They complement each other (probabilistic vs. margin-based vs. ensemble)
   - Range from simple (Naive Bayes) to complex (Random Forest)

3. **Comparison purpose**:
   - Demonstrates different approaches to the same problem
   - Shows trade-offs between speed, accuracy, and interpretability
   - Helps identify the best algorithm for this specific task

## Expected Results

The program will:
- Train all four classifiers
- Compare their accuracy scores
- Show detailed classification reports (precision, recall, F1-score)
- Display confusion matrices
- Identify the best-performing classifier
- Show feature importance (for Random Forest)

Typical performance on 20 Newsgroups:
- **Multinomial Naive Bayes**: ~80-85% accuracy
- **SVM (Linear)**: ~85-90% accuracy
- **Logistic Regression**: ~85-90% accuracy
- **Random Forest**: ~80-88% accuracy

(Actual results depend on the number of categories and features used)

## Customization

You can modify the program to:
- Use different categories: Change `selected_categories` in `main()`
- Adjust features: Modify `max_features`, `min_df`, `max_df` in `preprocess_and_vectorize()`
- Add more algorithms: Add new classifiers to the `classifiers` dictionary
- Use your own dataset: Replace the dataset loading with your own data

## Output

The program outputs:
1. Dataset information
2. Feature extraction details
3. Training progress for each classifier
4. Accuracy scores and cross-validation results
5. Detailed classification reports
6. Confusion matrices (visual or text-based)
7. Feature importance rankings
8. Algorithm comparison summary

