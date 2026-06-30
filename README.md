# ML Foundations with sklearn

Machine learning fundamentals with scikit-learn — built as part of a 
structured data science sprint.

## File Structure
- `ML algorithm.ipynb` — Decision Tree Classifier (fruit classification), 
  ML theory (supervised/unsupervised/reinforcement learning)
- `TEST SET CREATION.ipynb` — Housing dataset EDA, custom train/test split, 
  Stratified Shuffle Split
- `housing.csv` — Dataset used for practical ML work

## Topics Covered

### Decision Trees
- DecisionTreeClassifier — fruit classification example
- Gini impurity, tree visualization with `plot_tree`

### ML Theory
- Supervised, Unsupervised, Reinforcement Learning concepts
- Train/test split fundamentals, overfitting

### Practical ML — Housing Dataset (In Progress)
- EDA on housing data (`df.info()`, `df.describe()`, `value_counts()`)
- Custom train/test split function — `shuffle_and_split()` using 
  `np.random.permutation()` and index slicing
- **Stratified Shuffle Split** — preserving income category proportions 
  across train/test sets to avoid sampling bias
- RMSE & MAE error measurement concepts

## Key Concepts

| Concept | One-line Summary |
|---|---|
| Gini Impurity | 0.0 = pure node, 0.5 = max chaos (binary classification) |
| Overfitting | Model memorizes training data, fails on unseen data |
| Train/Test Split | Random index slicing — guarantees zero overlap |
| Sampling Bias | Random split may misrepresent rare categories |
| Stratified Split | Preserves category proportions across train/test |
| `.iloc` vs `.loc` | Position-based vs label-based row selection |

## Libraries Used
- `scikit-learn` — `DecisionTreeClassifier`, `plot_tree`, `StratifiedShuffleSplit`
- `pandas` — data loading, EDA, `.iloc`/`.loc` indexing
- `numpy` — `np.random.permutation`, `np.random.seed`
- `matplotlib` — tree visualization, histograms

## Status
🔄 In Progress 