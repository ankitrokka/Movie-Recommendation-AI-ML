
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.utils import shuffle
import warnings
warnings.filterwarnings('ignore')

# Set seaborn style
sns.set(style='whitegrid')


# File paths
DATA_DIR = os.path.join('data', 'ml-100k')
RESULTS_DIR = 'results'
RATINGS_FILE = os.path.join(DATA_DIR, 'u.data')
ITEM_FILE = os.path.join(DATA_DIR, 'u.item')
USER_FILE = os.path.join(DATA_DIR, 'u.user')

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)

# Color scheme
COLOR_DISLIKED = '#e74c3c'
COLOR_LIKED = '#2ecc71'


# Genre columns as per MovieLens 100K
GENRE_COLS = [
    'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime', 'Documentary',
    'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance',
    'Sci-Fi', 'Thriller', 'War', 'Western'
]


# 1. Data Loading and Preprocessing
print('--- Data Loading ---')
ratings = pd.read_csv(RATINGS_FILE, sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'], encoding='latin-1')
items = pd.read_csv(ITEM_FILE, sep='|', names=['movie_id', 'title', 'release_date', 'video_release_date', 'IMDb_URL'] + GENRE_COLS, encoding='latin-1', usecols=range(5+len(GENRE_COLS)))
users = pd.read_csv(USER_FILE, sep='|', names=['user_id', 'age', 'gender', 'occupation', 'zip_code'], encoding='latin-1')

# Extract release year from release_date
items['release_year'] = items['release_date'].str.extract(r'(\d{4})').astype(float)

# 2. Convert ratings to binary labels
ratings['preference'] = (ratings['rating'] >= 4).astype(int)

## 3. Merge ratings with movie genres, user info, and movie year
data = ratings.merge(items[['movie_id'] + GENRE_COLS + ['release_year']], on='movie_id', how='left')
data = data.merge(users[['user_id', 'age', 'gender', 'occupation']], on='user_id', how='left')

# Add user and movie average rating features
user_avg = ratings.groupby('user_id')['rating'].mean().rename('user_avg_rating')
movie_avg = ratings.groupby('movie_id')['rating'].mean().rename('movie_avg_rating')
data = data.join(user_avg, on='user_id')
data = data.join(movie_avg, on='movie_id')

# Drop rows with missing info
data = data.dropna(subset=GENRE_COLS + ['release_year', 'age', 'gender', 'occupation'])
print(f'Final dataset: {data.shape[0]} rows, {data.shape[1]} columns')

# 4. Exploratory Data Analysis & Visualizations
print('\n--- Exploratory Data Analysis ---')
# Class distribution
class_counts = data['preference'].value_counts().sort_index()
plt.figure(figsize=(10,6))
sns.barplot(x=class_counts.index.map({0:'Disliked', 1:'Liked'}), y=class_counts.values, palette=[COLOR_DISLIKED, COLOR_LIKED])
plt.title('Class Distribution (Liked vs Disliked)')
plt.xlabel('Preference')
plt.ylabel('Count')
for i, v in enumerate(class_counts.values):
    plt.text(i, v+500, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'class_distribution.png'), dpi=300)
plt.close()
print('Saved class distribution bar chart.')

# Rating distribution
plt.figure(figsize=(10,6))
sns.histplot(data['rating'], bins=np.arange(0.5, 6.5, 1), kde=False, color='#3498db')
plt.title('Rating Distribution')
plt.xlabel('Rating')
plt.ylabel('Count')
for p in plt.gca().patches:
    plt.text(p.get_x() + p.get_width()/2, p.get_height()+200, int(p.get_height()), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'rating_distribution.png'), dpi=300)
plt.close()
print('Saved rating distribution histogram.')

# Correlation heatmap (genres vs preference)
plt.figure(figsize=(10,6))
corr = data[GENRE_COLS + ['preference']].corr()
sns.heatmap(corr[['preference']].T, annot=True, cmap='coolwarm', cbar=True)
plt.title('Correlation: Genres vs Preference')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'correlation_heatmap.png'), dpi=300)
plt.close()
print('Saved correlation heatmap.')

# Rating boxplot
plt.figure(figsize=(10,6))
sns.boxplot(x=data['preference'].map({0:'Disliked', 1:'Liked'}), y=data['rating'], palette=[COLOR_DISLIKED, COLOR_LIKED])
plt.title('Rating Boxplot by Preference')
plt.xlabel('Preference')
plt.ylabel('Rating')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'rating_boxplot.png'), dpi=300)
plt.close()
print('Saved rating boxplot.')

# Genre distribution
genre_sums = data[GENRE_COLS].sum().sort_values(ascending=False)
plt.figure(figsize=(10,6))
sns.barplot(x=genre_sums.index, y=genre_sums.values, palette='viridis')
plt.title('Genre Distribution')
plt.xlabel('Genre')
plt.ylabel('Number of Ratings')
for i, v in enumerate(genre_sums.values):
    plt.text(i, v+500, str(int(v)), ha='center', fontweight='bold', fontsize=8)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'genre_distribution.png'), dpi=300)
plt.close()
print('Saved genre distribution bar chart.')



## Feature Engineering: Age binning and occupation grouping
data['age_bin'] = pd.cut(data['age'], bins=[0,18,25,35,45,55,100], labels=['Teen','Young Adult','Adult','Midlife','Senior','Elder'])
top_occupations = data['occupation'].value_counts().nlargest(10).index.tolist()
data['occ_group'] = data['occupation'].apply(lambda x: x if x in top_occupations else 'Other')

# Prepare features (genres, age_bin, gender, occ_group, release_year, user_avg_rating, movie_avg_rating)
feature_cols = GENRE_COLS + ['release_year', 'gender', 'age_bin', 'occ_group', 'user_avg_rating', 'movie_avg_rating']
X_raw = data[feature_cols]
y = data['preference'].values

# One-hot encode categorical features
cat_features = ['gender', 'age_bin', 'occ_group']
X_encoded = pd.get_dummies(X_raw, columns=cat_features)

# Standardize release_year, user_avg_rating, movie_avg_rating
scaler = StandardScaler()
X_encoded[['release_year', 'user_avg_rating', 'movie_avg_rating']] = scaler.fit_transform(X_encoded[['release_year', 'user_avg_rating', 'movie_avg_rating']])

# Shuffle data for cross-validation
X_encoded, y = shuffle(X_encoded, y, random_state=42)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded.values, y, test_size=0.2, random_state=42, stratify=y
)
print(f'Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples')


# Hyperparameter tuning for XGBoost
print('\n--- Hyperparameter Tuning: XGBoost ---')
xgb_params = {
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1, 0.2],
    'n_estimators': [100, 200],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}
xgb_grid = GridSearchCV(
    XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    xgb_params, cv=3, scoring='accuracy', n_jobs=-1
)
xgb_grid.fit(X_train, y_train)
print(f'Best XGBoost params: {xgb_grid.best_params_}')



# 6. Model Training and Evaluation

# 5. Model Training and Evaluation (simplified)

models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, min_samples_split=20, class_weight='balanced', random_state=42),
    'Naive Bayes': GaussianNB(),
    'XGBoost': xgb_grid.best_estimator_
}

results = {}
for name, model in models.items():
    print(f'\n--- Training {name} ---')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, 'predict_proba') else None
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
    # Cross-validation accuracy
    cv_acc = cross_val_score(model, X_encoded.values, y, cv=5, scoring='accuracy').mean()
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'roc_auc': roc,
        'cv_accuracy': cv_acc
    }
    print(f'Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}, ROC-AUC: {roc:.4f}, CV-Accuracy: {cv_acc:.4f}')

# 7. Model Comparison Table
metrics_df = pd.DataFrame({
    name: {
        'Accuracy': res['accuracy'],
        'Precision': res['precision'],
        'Recall': res['recall'],
        'F1-Score': res['f1'],
        'ROC-AUC': res['roc_auc']
    } for name, res in results.items()
}).T

# Highlight best model for each metric
best_metrics = metrics_df.idxmax()

print('\n--- Model Evaluation Summary ---')
print(metrics_df.round(4))
print('\nBest models per metric:')
for metric in metrics_df.columns:
    print(f'{metric}: {best_metrics[metric]}')

# Save comparison bar chart
plt.figure(figsize=(12,6))
metrics_df.plot(kind='bar', figsize=(12,6), colormap='Set2')
plt.title('Model Comparison (All Metrics)')
plt.ylabel('Score')
plt.ylim(0,1)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison.png'), dpi=300)
plt.close()
print('Saved model comparison bar chart.')

# 8. Confusion Matrices
for name, res in results.items():
    cm = confusion_matrix(y_test, res['y_pred'])
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', cbar=False,
                xticklabels=['Disliked', 'Liked'], yticklabels=['Disliked', 'Liked'])
    plt.title(f'Confusion Matrix: {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'confusion_matrix_{name.replace(" ", "_").lower()}.png'), dpi=300)
    plt.close()
    print(f'Saved confusion matrix for {name}.')

## 9. Feature Importance (XGBoost)
xgb_model = results['XGBoost']['model']
if hasattr(xgb_model, 'feature_importances_'):
    importances = xgb_model.feature_importances_
    feature_names = X_encoded.columns.tolist()
    plt.figure(figsize=(12,6))
    sns.barplot(x=feature_names, y=importances, palette='Blues_d')
    plt.title('XGBoost Feature Importances')
    plt.xlabel('Feature')
    plt.ylabel('Importance')
    for i, v in enumerate(importances):
        plt.text(i, v+0.01, f'{v:.2f}', ha='center', fontweight='bold', fontsize=8)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'xgboost_feature_importance.png'), dpi=300)
    plt.close()
    print('Saved XGBoost feature importance chart.')

# 10. Sample Prediction Demo
print('\n--- Sample Prediction Demo ---')
sample_idx = np.random.choice(X_test.shape[0], 1)[0]
sample_features = X_test[sample_idx].reshape(1, -1)
sample_true = y_test[sample_idx]

best_model_name = best_metrics['F1-Score']
best_model = results[best_model_name]['model']
if best_model_name in ['Logistic Regression', 'Naive Bayes']:
    sample_features_scaled = scaler.transform(sample_features)
    sample_pred = best_model.predict(sample_features_scaled)[0]
else:
    sample_pred = best_model.predict(sample_features)[0]

print(f'Sample genres: {dict(zip(GENRE_COLS, sample_features.flatten()))}')
print(f'True label: {"Liked" if sample_true==1 else "Disliked"}')
print(f'Predicted by {best_model_name}: {"Liked" if sample_pred==1 else "Disliked"}')

print('\n--- Script Complete ---')
print(f'All results and plots saved in "{RESULTS_DIR}" folder.')
