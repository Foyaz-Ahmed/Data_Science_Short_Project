import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer


# =========================
# Load datasets
# =========================
train_df = pd.read_csv("Lobster_train.csv")
val_df   = pd.read_csv("Lobster_val.csv")
test_df  = pd.read_csv("Lobster_test.csv")

X_train = train_df.drop("is_hit", axis=1)
y_train = train_df["is_hit"]

X_val = val_df.drop("is_hit", axis=1)
y_val = val_df["is_hit"]

X_test = test_df.copy()

num_cols = train_df.select_dtypes(include=["int64", "float64"]).columns

# Categorical features
cat_cols = train_df.select_dtypes(include=["object"]).columns

# Fill missing values
train_df[num_cols] = train_df[num_cols].fillna(train_df[num_cols].median())
train_df[cat_cols] = train_df[cat_cols].fillna("Unknown")

#Check Target Distribution (Class Imbalance)
train_df["is_hit"].value_counts(normalize=True)

sns.countplot(x="is_hit", data=train_df, palette='viridis')
plt.title("Class Distribution of Hit vs Non-Hit Songs")
plt.show()


#Univariate Analysis (Numerical)
train_df[num_cols].hist(bins=30, figsize=(15,12))
plt.suptitle("Univariate Distribution of Numerical Features")
plt.show()


# =========================
# Question 1: Energy & Loudness (With Detailed Answer)
# =========================
print("\n" + "="*50)
print("QUESTION 1: How Do Hit and Non-Hit Songs Differ in Energy and Loudness?")
print("="*50)

# Visualization
sns.boxplot(x="is_hit",hue="is_hit",
    palette="Set2", y="energy_level", data=train_df)
plt.title("Energy Level vs Hit")
plt.show()

sns.boxplot(x="is_hit", hue="is_hit",
    palette="Set2", y="loudness_db", data=train_df)
plt.title("Loudness vs Hit")
plt.show()

# Statistical Test
t_stat_energy, p_val_energy = stats.ttest_ind(
    train_df[train_df.is_hit==1]["energy_level"],
    train_df[train_df.is_hit==0]["energy_level"]
)

t_stat_loud, p_val_loud = stats.ttest_ind(
    train_df[train_df.is_hit==1]["loudness_db"],
    train_df[train_df.is_hit==0]["loudness_db"]
)

# Calculating Means for Interpretation
hit_energy_mean = train_df[train_df.is_hit==1]["energy_level"].mean()
non_hit_energy_mean = train_df[train_df.is_hit==0]["energy_level"].mean()

hit_loud_mean = train_df[train_df.is_hit==1]["loudness_db"].mean()
non_hit_loud_mean = train_df[train_df.is_hit==0]["loudness_db"].mean()

# Text Output
print(f"Energy Analysis:")
print(f"  - Mean Energy (Hit):    {hit_energy_mean:.4f}")
print(f"  - Mean Energy (Non-Hit): {non_hit_energy_mean:.4f}")
print(f"  - T-Test P-Value:       {p_val_energy:.4e}")
print(f"  - Conclusion:            {'Significant difference found.' if p_val_energy < 0.05 else 'No significant difference found.'}")

print(f"\nLoudness Analysis:")
print(f"  - Mean Loudness (Hit):    {hit_loud_mean:.4f} dB")
print(f"  - Mean Loudness (Non-Hit): {non_hit_loud_mean:.4f} dB")
print(f"  - T-Test P-Value:        {p_val_loud:.4e}")
print(f"  - Conclusion:             {'Significant difference found.' if p_val_loud < 0.05 else 'No significant difference found.'}")


# =========================
# Question 2: Genre influence (With Detailed Answer)
# =========================
print("\n" + "="*50)
print("QUESTION 2: Does Genre Influence the Probability of a Song Being a Hit?")
print("="*50)

# Visualization
# train_df.groupby("genre")["is_hit"].mean().plot(kind="bar")
# plt.title("Hit Probability by Genre")
# plt.ylabel("Hit Probability")
# plt.show()

genre_hit_rate = train_df.groupby("genre")["is_hit"].mean().sort_values(ascending=False)

plt.figure(figsize=(12, 6))

# We use the genre_hit_rate Series index for X and values for Y
sns.barplot(x=genre_hit_rate.index, y=genre_hit_rate.values, palette="viridis")

plt.title("Hit Probability by Genre", fontsize=14, fontweight='bold')
plt.ylabel("Hit Probability (0 to 1)", fontsize=12)
plt.xlabel("Genre", fontsize=12)

# Rotate x-axis labels so long genre names don't overlap
plt.xticks(rotation=45, ha='right')

plt.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.8)

plt.tight_layout()
plt.show()

# Analysis
genre_hit_rates = train_df.groupby("genre")["is_hit"].mean().sort_values(ascending=False)
highest_genre = genre_hit_rates.idxmax()
highest_rate = genre_hit_rates.max()

print(f"Genre Analysis:")
print(f"  - Total Genres analyzed: {len(genre_hit_rates)}")
print(f"  - Highest Hit Rate Genre: '{highest_genre}' with a rate of {highest_rate:.2%}")
print(f"  - Lowest Hit Rate Genre:  '{genre_hit_rates.idxmin()}' with a rate of {genre_hit_rates.min():.2%}")
print(f"  - Observation: Genre appears to have a varying impact on hit status based on visualization.")


# =========================
# Question 3: Feature redundancy (With Detailed Answer)
# =========================
print("\n" + "="*50)
print("QUESTION 3: Are Popular Audio Features Redundant?")
print("="*50)

# Visualization
corr = train_df.select_dtypes(include=np.number).corr()
ax = sns.heatmap(corr, cmap="coolwarm", center=0, fmt=".2f",  linewidths=0.5, annot=True)
plt.title("Feature Correlation Heatmap")
ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=45,
    ha="right",
    fontsize=10   # 👈 reduce font size
)
ax.set_yticklabels(
    ax.get_yticklabels(),
    fontsize=9
)

plt.show()

# Analysis Logic: Find correlations > 0.7 or < -0.7
high_corr_pairs = []
threshold = 0.7

for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        val = corr.iloc[i, j]
        if abs(val) > threshold:
            high_corr_pairs.append((corr.columns[i], corr.columns[j], val))

print("Redundancy Analysis:")
if high_corr_pairs:
    print(f"  - Found {len(high_corr_pairs)} pairs of highly correlated features (Threshold |r| > {threshold}):")
    for pair in high_corr_pairs:
        print(f"    -> '{pair[0]}' and '{pair[1]}': Correlation = {pair[2]:.2f}")
else:
    print(f"  - No pairs found with correlation higher than {threshold}.")
    print("  - Conclusion: Major audio features appear to be independent (not redundant).")


# =========================
# Question 4: Danceability (With Detailed Answer)
# =========================
print("\n" + "="*50)
print("QUESTION 4: Is Danceability Meaningfully Higher in Hit Songs?")
print("="*50)

# Visualization
sns.violinplot(x="is_hit", hue="is_hit",
    palette="Set2", y="dance_score", data=train_df)
plt.title("Danceability vs Hit")
plt.show()

# Statistical Test
t_stat_dance, dance_p = stats.ttest_ind(
    train_df[train_df.is_hit==1]["dance_score"],
    train_df[train_df.is_hit==0]["dance_score"],
    equal_var=False
)

hit_dance_mean = train_df[train_df.is_hit==1]["dance_score"].mean()
non_hit_dance_mean = train_df[train_df.is_hit==0]["dance_score"].mean()

print("Danceability Analysis:")
print(f"  - Mean Danceability (Hit):    {hit_dance_mean:.4f}")
print(f"  - Mean Danceability (Non-Hit): {non_hit_dance_mean:.4f}")
print(f"  - T-Test P-Value:             {dance_p:.4e}")
print(f"  - Conclusion:                  {'Significant difference found.' if dance_p < 0.05 else 'No significant difference found.'}")


# =========================
# Preprocessing + Model
# =========================
num_cols = [
    "dance_score", "energy_level", "loudness_db", "speech_ratio",
    "acoustic_score", "instrumental_ratio", "live_score",
    "mood_positivity", "beats_per_min", "duration_millisec"
]

cat_cols = ["genre", "key", "mode", "time_sig"]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

rf = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1 # Use all cores for faster training
    ))
])

print("\n" + "="*50)
print("TRAINING MODEL")
print("="*50)
print("Initializing Random Forest Classifier with 200 estimators...")
print("Please wait while the model fits the data...")
rf.fit(X_train, y_train)
print("Training Complete.")


# =========================
# Question 5: Better than chance?
# =========================
print("\n" + "="*50)
print("QUESTION 5: Can Audio Features Predict Hit Songs Better Than Chance?")
print("="*50)

y_train_pred = rf.predict(X_train)
y_val_pred   = rf.predict(X_val)

train_acc = accuracy_score(y_train, y_train_pred)
val_acc   = accuracy_score(y_val, y_val_pred)

# Baselines provided by user
predefined_train_acc = 0.9219
predefined_test_acc  = 0.8566 # Rounded from 0.85666

print("\n--- Performance Metrics ---")
print(f"Our Model - Train Accuracy: {train_acc:.4f}")
print(f"Our Model - Test Accuracy:  {val_acc:.4f}")
print(f"Predefined Baseline - Train:     {predefined_train_acc:.4f}")
print(f"Peacher Baseline - Test:      {predefined_test_acc:.4f}")


print("\nAnswer to Question 5:")
if val_acc > predefined_test_acc:
    print("YES — Audio features can predict hit songs better than chance.")
else:
    print("NO — Audio features do not outperform the baseline.")

print("\n--- Comparison with predefined baseline ---")
if val_acc > predefined_test_acc:
    print("SUCCESS: Model (Test Acc: {:.2%}) performs BETTER than the predefined baseline (Test Acc: {:.2%}).".format(val_acc, predefined_test_acc))
else:
    print("RESULT: Model (Test Acc: {:.2%}) does NOT beat the predefined baseline (Test Acc: {:.2%}).".format(val_acc, predefined_test_acc))

print("\n--- Detailed Classification Report (Validation Set) ---")
print(classification_report(y_val, y_val_pred))


# =========================
# Final Test Prediction (ADD is_hit column)
# =========================
print("\n" + "="*50)
print("GENERATING FINAL SUBMISSION FILE")
print("="*50)

# Predict hit / non-hit for test data
test_pred = rf.predict(X_test)

# Copy original test dataframe
test_with_pred = test_df.copy()

# Add predicted label as is_hit
test_with_pred["is_hit"] = test_pred

# Save full dataset with predictions
output_filename = "final_predictions.csv"
test_with_pred.to_csv(output_filename, index=False)
print(f"Saved {output_filename} with predicted label successfully done.")