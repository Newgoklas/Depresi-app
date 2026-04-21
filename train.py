import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# load data
df = pd.read_csv("Depresi.csv")

# ======================
# CLEANING
# ======================
df = df.dropna(subset=['Depression'])

num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

for col in num_cols:
    df[col] = df[col].astype(float)
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# ======================
# ENCODING
# ======================
df = pd.get_dummies(df, drop_first=True)

# ======================
# SPLIT
# ======================
X = df.drop('Depression', axis=1)
y = df['Depression']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ======================
# MODEL
# ======================
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ======================
# SAVE
# ======================
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns, "columns.pkl")

print("✅ Model berhasil disimpan!")