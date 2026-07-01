# ML Foundations with sklearn

Machine learning fundamentals with scikit-learn — built as part of a structured data science sprint.

## File Structure
- `ML algorithm.ipynb` — Decision Tree Classifier (fruit classification), 
  ML theory (supervised/unsupervised/reinforcement learning)
- `TEST SET CREATION.ipynb` — Housing dataset EDA, custom train/test 
  split, Stratified Shuffle Split
- `VISUALISING DATA.ipynb` — Correlation analysis, geographic scatter 
  plots, income category visualization
- `FURTHER PRE-PROCESSING.ipynb` — SimpleImputer, separating features 
  from labels, converting NumPy array back to DataFrame
- `HANDLING CATEGORICAL ATT....ipynb` — OrdinalEncoder vs OneHotEncoder, 
  sparse matrix conversion with `.toarray()`
- `FEATURE SCALING.ipynb` — MinMaxScaler vs StandardScaler, when to use 
  each based on outliers
- `housing.csv` — California housing dataset used throughout 

## Topics Covered

### Decision Trees
- DecisionTreeClassifier — fruit classification example
- Gini impurity, tree visualization with `plot_tree`

### ML Theory
- Supervised, Unsupervised, Reinforcement Learning concepts
- Train/test split fundamentals, overfitting

### Practical ML — Housing Dataset (Section 14, In Progress)
- EDA on housing data (`df.info()`, `df.describe()`, `value_counts()`)
- Custom train/test split — `shuffle_and_split()` with `np.random.permutation()`
- Stratified Shuffle Split — preserving income category proportions
- RMSE & MAE error measurement
- Handling missing values — `SimpleImputer(strategy='median')`
- Categorical encoding — `OrdinalEncoder` vs `OneHotEncoder`
- Feature Scaling — `MinMaxScaler` vs `StandardScaler`

## Key Concepts

| Concept | One-line Summary |
|---|---|
| Gini Impurity | 0.0 = pure node, 0.5 = max chaos (binary classification) |
| Overfitting | Model memorizes training data, fails on unseen data |
| Train/Test Split | Random index slicing — guarantees zero overlap |
| Sampling Bias | Random split may misrepresent rare categories |
| Stratified Split | Preserves category proportions across train/test |
| `.iloc` vs `.loc` | Position-based vs label-based row selection |
| SimpleImputer | Fills missing values with median/mean/most_frequent |
| OrdinalEncoder | Converts categories to numbers — implies false order |
| OneHotEncoder | Creates binary columns per category — no false ranking |
| Sparse Matrix | Stores only non-zero values — `.toarray()` to convert |
| MinMaxScaler | Scales to fixed range — sensitive to outliers |
| StandardScaler | Zero mean, unit variance — robust to outliers |

## Libraries Used
- `scikit-learn` — `DecisionTreeClassifier`, `plot_tree`, `StratifiedShuffleSplit`
- `pandas` — data loading, EDA, `.iloc`/`.loc` indexing
- `numpy` — `np.random.permutation`, `np.random.seed`
- `matplotlib` — tree visualization, histograms
- `sklearn.impute` — `SimpleImputer`
- `sklearn.preprocessing` — `OrdinalEncoder`, `OneHotEncoder`, 
  `MinMaxScaler`, `StandardScaler`

## Status
🔄 In Progress 