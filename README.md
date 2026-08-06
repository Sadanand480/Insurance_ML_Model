# Medical Insurance Charges Prediction

My first end-to-end machine learning project — predicting individual medical insurance charges from demographic and lifestyle features, using exploratory data analysis, statistically validated feature engineering, and a baseline regression model.

## Dataset

The classic [medical insurance costs dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) — 1,338 records with the following features:

| Feature | Description |
|---|---|
| `age` | Age of the primary beneficiary |
| `sex` | Male / female |
| `bmi` | Body mass index |
| `children` | Number of dependents covered |
| `smoker` | Smoking status |
| `region` | Residential area in the US |
| `charges` | Individual medical costs billed by insurance (target) |

## Project Workflow

**1. Exploratory Data Analysis**
- Checked distributions, missing values, and outliers for all numeric features
- Found `charges` is heavily right-skewed — a small subset of people (mostly smokers) drive very high costs
- Visualized relationships with histograms, boxplots, count plots, and a correlation heatmap

**2. Data Cleaning**
- Removed 1 duplicate row
- Encoded `sex` → `is_female` and `smoker` → `is_smoker` as binary flags
- One-hot encoded `region`

**3. Feature Engineering**
- Binned `bmi` into clinical categories (Underweight / Normal / Overweight / Obese)
- Scaled continuous features (`age`, `children`, `bmi`) with `StandardScaler`
- **Validated feature selection statistically** rather than guessing:
  - Pearson correlation against `charges` for numeric/binary features
  - Chi-square test of independence (on quartile-binned `charges`) for categorical features
- Final feature set: `age`, `bmi`, `children`, `is_smoker`, `bmi_category_Overweight`, `bmi_category_Normal`

**4. Modeling**
- 80/20 train-test split
- Baseline Linear Regression model

## Results

| Metric | Score |
|---|---|
| R² | 0.806 |
| Adjusted R² | 0.802 |

**Key finding:** `is_smoker` is by far the strongest predictor of medical charges (Pearson r ≈ 0.79). Smokers pay **~3.8x more** on average ($32,050 vs $8,434). Age and BMI/obesity status have weaker but still meaningful positive relationships. Region and sex have almost no linear relationship with charges and were dropped after statistical testing.
