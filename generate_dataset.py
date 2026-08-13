# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "numpy",
#     "scikit-learn",
# ]
# ///
"""
Generate hackathon dataset: mimic Kaggle distributions, trim, light engineering only.
Let models fall where they may — the comparison is genuinely open-ended.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

np.random.seed(42)
N = 1500

# ── Features (distributions matched to Kaggle dataset description) ──

age = np.random.randint(18, 25, size=N)
study_hours = np.round(np.clip(np.random.normal(4.0, 1.8, N), 0.5, 10.0), 1)
sleep_hours = np.round(np.clip(np.random.normal(6.5, 1.5, N), 3.0, 10.0), 1)
phone_usage = np.round(np.clip(np.random.normal(4.0, 1.5, N), 0.5, 8.0), 1)

# Social media is naturally a *subset* of phone usage — this creates
# realistic multicollinearity without any artificial engineering
social_media = np.round(np.clip(phone_usage * 0.7 + np.random.normal(0, 0.4, N), 0.2, 6.0), 1)

attendance = np.round(np.clip(np.random.normal(75, 15, N), 20, 100), 1)
stress_level = np.random.randint(1, 11, size=N)
assignments_completed = np.random.randint(3, 30, size=N)

# ── Target: productivity_score ──
# Realistic mix: mostly linear effects + a mild non-linear sleep effect
# (it's genuinely true that both too little AND too much sleep hurts productivity)

productivity = (
    study_hours * 3.8
    + attendance * 0.13
    + assignments_completed * 0.65
    - phone_usage * 2.0
    - stress_level * 1.0
    + age * 0.2
    # Mild inverted-U for sleep (realistic, not exaggerated)
    - 1.2 * (sleep_hours - 7.0) ** 2 + 6.0
    # Noise — real data is messy
    + np.random.normal(0, 4.0, N)
)

# Scale to roughly 0–100
productivity = (productivity - productivity.min()) / (productivity.max() - productivity.min()) * 85 + 8
productivity = np.round(np.clip(productivity, 5, 98), 1)

# ── Build & save ──

df = pd.DataFrame({
    'age': age,
    'study_hours_per_day': study_hours,
    'sleep_hours': sleep_hours,
    'phone_usage_hours': phone_usage,
    'social_media_hours': social_media,
    'attendance_percentage': attendance,
    'stress_level': stress_level,
    'assignments_completed': assignments_completed,
    'productivity_score': productivity,
})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv('student_productivity_hackathon.csv', index=False)

print(f"Saved: {df.shape[0]} rows × {df.shape[1]} columns\n")
print(df.describe().round(2).to_string())
print()

# ── Correlations ──
corr = df.corr()
print("CORRELATIONS with productivity_score:")
for c in df.columns[:-1]:
    print(f"  {c:30s} r = {corr.loc[c,'productivity_score']:+.3f}")
print(f"  phone ↔ social_media          r = {corr.loc['phone_usage_hours','social_media_hours']:+.3f}\n")

# ── Models ──
X = df.drop('productivity_score', axis=1)
y = df['productivity_score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression().fit(X_train, y_train)
y_lr = lr.predict(X_test)
print(f"LR:  R²={r2_score(y_test,y_lr):.4f}  MAE={mean_absolute_error(y_test,y_lr):.4f}  RMSE={np.sqrt(mean_squared_error(y_test,y_lr)):.4f}")
print("  Coefficients:")
for f, c in zip(X.columns, lr.coef_):
    print(f"    {f:30s} {c:+.4f}")
print(f"    intercept                      {lr.intercept_:+.4f}\n")

for d in [3, 4, 5, 6, 8, None]:
    dt = DecisionTreeRegressor(max_depth=d, random_state=42).fit(X_train, y_train)
    y_dt = dt.predict(X_test)
    tag = "  <<<" if d == 5 else ""
    print(f"DT(depth={str(d):>4s}): R²={r2_score(y_test,y_dt):.4f}  MAE={mean_absolute_error(y_test,y_dt):.4f}  RMSE={np.sqrt(mean_squared_error(y_test,y_dt)):.4f}{tag}")

# Feature importances for depth=5
dt5 = DecisionTreeRegressor(max_depth=5, random_state=42).fit(X_train, y_train)
print("\nDT(depth=5) feature importances:")
for f, i in sorted(zip(X.columns, dt5.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:30s} {i:.4f}")

# Sleep effect
print("\nSLEEP vs PRODUCTIVITY:")
for interval, avg in df.groupby(pd.cut(df['sleep_hours'], bins=[2.5,4.5,5.5,6.5,7.5,8.5,10.5]), observed=True)['productivity_score'].mean().items():
    print(f"  {str(interval):15s} avg = {avg:.1f}")

# Multicollinearity trap
sm_idx = list(X.columns).index('social_media_hours')
print(f"\nMULTICOLLINEARITY: social_media corr={corr.loc['social_media_hours','productivity_score']:+.3f}, LR coef={lr.coef_[sm_idx]:+.4f}")

# Feature removal
X2 = X.drop('social_media_hours', axis=1)
Xtr2, Xte2, ytr2, yte2 = train_test_split(X2, y, test_size=0.2, random_state=42)
lr2 = LinearRegression().fit(Xtr2, ytr2)
print(f"\nAfter removing social_media_hours:")
print(f"  LR R²: {r2_score(y_test,y_lr):.4f} → {r2_score(yte2,lr2.predict(Xte2)):.4f}")
print("  LR coefs after removal:")
for f, c in zip(X2.columns, lr2.coef_):
    print(f"    {f:30s} {c:+.4f}")

# Example rows
print("\nEXAMPLE ROWS:")
for label, cond in [("low sleep", lambda r: 3.5<=r['sleep_hours']<=4.5), ("optimal sleep", lambda r: 6.5<=r['sleep_hours']<=7.5 and r['stress_level']<=4)]:
    for i in range(len(X_test)):
        idx = X_test.index[i]
        row = X_test.loc[idx]
        if cond(row):
            print(f"  {label} (idx={idx}): {dict(row)}")
            print(f"    actual={y_test.loc[idx]}, lr={lr.predict(row.values.reshape(1,-1))[0]:.1f}, dt5={dt5.predict(row.values.reshape(1,-1))[0]:.1f}")
            break
