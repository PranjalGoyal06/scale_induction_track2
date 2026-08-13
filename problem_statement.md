# 🎯 Data Science Hackathon: Student Productivity Prediction

**Duration:** 24 Hours
**Format:** Solo Participant
**AI Policy:** AI tools (like ChatGPT, Claude, Gemini) are explicitly allowed and encouraged for learning! However, you must understand your own code and results. You will be tested on your understanding via a "viva" (a brief Q&A with judges). Blind copy-pasting won't score well!

Welcome to your first data science hackathon! We are thrilled to have you here. This challenge is designed specifically for first-year students with zero prior machine learning experience. It's all about learning, exploring data, and having fun. You'll build real predictive models and learn how they work behind the scenes. Good luck, and don't forget to learn along the way! 🚀

---

## 1. PROBLEM STATEMENT & LEARNING GOALS

**Scenario:** You're a first-year student. Your college has surveyed 1,500 students about their daily habits — how much they study, sleep, use their phones, attend classes, etc. — and measured a "productivity score" for each. Your job: build two different predictive models and figure out which one works better for THIS data, and why.

**Target:** `productivity_score` (a number from 0-100 representing how productive each student was).

### Learning Objectives:
By the end of this hackathon, you will be able to:
1. Understand what it means for a model to "fit" data.
2. Read and interpret a regression coefficient in plain English.
3. Trace how a decision tree makes a prediction step by step.
4. Know the difference between correlation and prediction.
5. Evaluate a model beyond just one accuracy number.
6. Communicate data findings clearly to a non-technical audience.

---

## 2. THE DATASET

The CSV file `student_productivity_hackathon.csv` will be shared via GitHub. It contains 1,500 rows and 9 columns.

Here is a breakdown of what each column means in plain English:
- `age` — Student's age (18-24)
- `study_hours_per_day` — Average hours spent studying per day
- `sleep_hours` — Average hours of sleep per night
- `phone_usage_hours` — Hours spent on phone daily
- `social_media_hours` — Hours spent specifically on social media daily
- `attendance_percentage` — Class attendance as a percentage
- `stress_level` — Self-reported stress (1-10 scale)
- `assignments_completed` — Number of assignments completed
- `productivity_score` — **TARGET** — overall productivity rating (0-100)

*Note: A template Google Colab notebook is provided for your convenience to help you get started, but it is NOT mandatory to use. You are totally free to work in any Python environment (like Jupyter, VS Code) and structure your code however you want.*

---

## 3. TASKS & DELIVERABLES

Follow these step-by-step instructions. Don't worry if you get stuck—use your resources and AI to help you figure it out!

### Task 1: Load & Explore the Data 📊
- Load the CSV into a pandas DataFrame.
- Print basic stats (use methods like `.describe()`, `.shape`, etc.).
- Create a scatter plot of `study_hours_per_day` vs `productivity_score`.
- Create a correlation heatmap of all features.
- Write 2-3 observations about what you notice from these visualizations.

### Task 2: Prepare the Data 🛠️
- Separate your features (`X`) and your target (`y`).
- Split the dataset into 80% training data and 20% testing data (use `random_state=42` so your results are reproducible).

### Task 3: Train a Linear Regression Model 📈
- Create, train, and predict with a `LinearRegression` model.
- Report the R², MAE, and RMSE on the test set.
- Print the model's coefficients and interpret at least two of them in plain English.

### Task 4: Train a Decision Tree Model 🌳
- Create, train, and predict with a `DecisionTreeRegressor` (try setting `max_depth=5`).
- Report the same metrics: R², MAE, and RMSE.
- Visualize the tree (use sklearn's `plot_tree`, but limit the depth so you can actually read it!).

### Task 5: Compare Both Models ⚖️
- Compare the metrics side by side.
- Create an "Actual vs Predicted" scatter plot for BOTH models (side by side).
- Write a clear paragraph answering: Which model is better for this dataset and WHY? Tie your reasoning to specific things you observed in the data.

### Task 6: Understanding Checks 🧠
- Answer the specific questions listed in Section 5 below. *(IMPORTANT — these count for 30% of your score!)*

### Task 7: Reflection 💡
- Write a short paragraph: Where did AI tools help you during this hackathon? Where were they wrong or misleading?

### Deliverables:
- Your completed notebook (`.ipynb` file).
- A short written report (1 page max, PDF or Google Doc) summarizing your findings.

---

## 4. EVALUATION RUBRIC (100 points total)

**Emphasis:** Understanding and explanation are worth MORE than just getting a high model accuracy. A student who builds a simple model but can explain every part of it will outscore a student with a complex, mysterious pipeline they can't explain.

| Criterion | Weight | Excellent (full marks) | Okay (half marks) | Weak (minimal marks) |
|-----------|--------|----------------------|--------------------|-----------------------|
| **Correctness of Pipeline** | 20 | Both models run correctly, metrics are computed properly, all required plots are present and labeled. | Models run but with minor issues (e.g. missing one metric, unlabeled plots). | Code has errors, models don't produce predictions, missing major steps. |
| **Quality of Comparison & Analysis** | 35 | Comparison references specific data patterns (e.g. non-linear relationships, correlated features), explains WHY one model does better/worse, shows genuine insight. | Generic comparison ("DT is better because it handles non-linearity") without tying it to this specific dataset. | No comparison, or just restates metric numbers without interpretation. |
| **Understanding Checks / Viva** | 30 | Can explain coefficients, trace tree decisions, predict effects of changes, identify the multicollinearity issue — all in their own words. | Can answer some questions but struggles with others, partially understands. | Cannot explain their own code, gives memorized/copied answers that don't match when probed. |
| **Communication & Report** | 15 | Report is clear, well-organized, uses proper terminology, visualizations support the narrative. | Report exists but is unclear or disorganized. | No report, or report is just code output pasted in. |

---

## 5. UNDERSTANDING CHECKS

These questions must be answered in your notebook AND you may be asked about them in a live viva (Q&A) with the judges:

1. Pick the coefficient for `study_hours_per_day` from your Linear Regression model. Explain in one plain-English sentence what this number means. *(e.g., "For every extra hour of study, the model predicts productivity goes up/down by ___ points, holding everything else the same.")*
2. Look at the coefficient for `social_media_hours`. Now look at its correlation with `productivity_score`. Do the signs match? If not, can you explain why this might happen? *(Hint: look at how correlated `social_media_hours` is with another feature.)*
3. Pick ONE specific row from your test set. Using your decision tree visualization, manually trace which path that row follows through the tree. What does the tree predict? Does it match your code's prediction?
4. What happens to your Linear Regression's R² if you remove `social_media_hours` from the features and retrain? Does it go up, down, or stay roughly the same? Why?
5. Look at how `sleep_hours` relates to `productivity_score`. Is the relationship purely linear (a straight line), or is something more complex going on? Plot `sleep_hours` vs `productivity_score` as a scatter plot and describe what you see.
6. If you set your Decision Tree's `max_depth=None` (unlimited depth), what happens to its training score vs test score? What is this phenomenon called?
7. A friend says: "Social media is GOOD for productivity because the regression coefficient is positive!" Is this correct? Write 2-3 sentences explaining why or why not.

### Live Viva Script (What judges might ask you!)
*Be prepared for questions like these during judging:*
- "Point to a coefficient in your model and tell me what it means in real life."
- "Walk me through how your decision tree would predict this example row." *(The judge will provide a row of data)*
- "If I removed `phone_usage_hours` from both models, which model's score would change more? Why?"

---

## 6. HINTS & STARTER RESOURCES

### Starter Code
```python
# Imports you'll need
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load the dataset (replace with your GitHub link)
df = pd.read_csv('YOUR_LINK_HERE')
print(df.head())
print(df.shape)
```

### Key Terms Explained 📖

- **Linear Regression**: Imagine drawing the "best straight line" through a scatter plot. Linear regression finds the line (actually a multi-dimensional surface) that minimizes the gap between its predictions and the actual values. Each feature gets a "coefficient" — a number that says how much the prediction changes when that feature goes up by 1 unit.
- **Decision Tree**: Think of it like a flowchart of yes/no questions. "Is study_hours > 4.5? If yes, go left. Is sleep_hours > 6? If yes, go left again..." At the end of each path is a prediction. The tree learns which questions to ask and in what order.
- **R² (R-squared)**: How much of the variation in productivity scores your model explains. R²=1.0 means perfect predictions. R²=0.0 means your model is no better than just guessing the average every time. Higher is better.
- **Train/Test Split**: You split your data into two parts: one to teach the model (training set, 80%) and one to test it on data it has never seen (test set, 20%). This tells you how well the model generalizes to new students, not just the ones it memorized.
- **MAE (Mean Absolute Error)**: On average, how many points off are your predictions? If MAE=5, your model is typically wrong by about 5 productivity points. Lower is better.
- **RMSE (Root Mean Squared Error)**: Similar to MAE but penalizes large errors more heavily. If your model is usually close but occasionally way off, RMSE will be much higher than MAE. Lower is better.

### 🤖 How to Use AI Well (vs. Badly)

✅ **DO:**
- Ask AI to explain concepts you don't understand ("What is R-squared in simple terms?")
- Ask AI to debug error messages ("I'm getting this error when I run sklearn, what's wrong?")
- Ask AI to explain what a piece of code does line-by-line
- Use AI to learn plotting syntax ("How do I make a scatter plot with matplotlib?")

❌ **DON'T:**
- Ask AI to write your entire analysis and copy-paste it — the viva will catch this!
- Trust AI's interpretation of YOUR specific results without checking — AI doesn't see your actual numbers.
- Copy a generic "which model is better" answer — it needs to be about THIS dataset.
- Skip understanding what your code does — you WILL be asked to explain it.

### Useful Learning Resources 🔗

**Linear Regression:**
- [StatQuest: Linear Regression (YouTube, ~12 min)](https://www.youtube.com/watch?v=7ArmBVF2dCs)
- [Google's Machine Learning Crash Course — Linear Regression](https://developers.google.com/machine-learning/crash-course/linear-regression)

**Decision Trees:**
- [StatQuest: Decision Trees (YouTube, ~18 min)](https://www.youtube.com/watch?v=_L39rN6gz7Y)
- [Visual Introduction to Decision Trees](https://www.r2d3.us/visual-intro-to-machine-learning-part-1/)

**Python Libraries:**
- [Pandas in 10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html)
- [Matplotlib tutorial](https://matplotlib.org/stable/tutorials/pyplot.html)
- [Scikit-learn getting started](https://scikit-learn.org/stable/getting_started.html)
- [Seaborn heatmap tutorial](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
