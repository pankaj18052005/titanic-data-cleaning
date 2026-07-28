# Task 1 - Data Cleaning & Preprocessing

**Elevate Labs - AI & ML Internship**

Cleaning and preprocessing the Titanic dataset so it is ready for machine learning.

---

## Objective

Take a raw, messy dataset and convert it into a clean, fully numeric table with no missing
values, no extreme outliers, and all features on a comparable scale.

## Tools Used

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn

---

## Dataset

Titanic dataset - 891 passengers, 12 columns.

| Column | Description |
|---|---|
| PassengerId | Row identifier |
| Survived | Target: 0 = did not survive, 1 = survived |
| Pclass | Ticket class (1, 2, 3) |
| Name | Passenger name |
| Sex | male / female |
| Age | Age in years |
| SibSp | Number of siblings / spouses aboard |
| Parch | Number of parents / children aboard |
| Ticket | Ticket number |
| Fare | Ticket price |
| Cabin | Cabin number |
| Embarked | Port of embarkation (C, Q, S) |

---

## Steps Performed

### 1. Import and explore

Loaded the CSV and inspected it with `.head()`, `.info()`, `.isnull().sum()` and `.describe()`.

Problems found:

- `Age` - 177 missing values
- `Cabin` - 687 of 891 missing (77%)
- `Embarked` - 2 missing values
- `Sex` and `Embarked` are text, not numbers
- `Fare` ranges from 0 to 512 while the median is 14 → outliers present

### 2. Handle missing values

| Column | Action | Reason |
|---|---|---|
| `Cabin` | Dropped the column | 77% missing - nothing reliable to impute from |
| `Age` | Filled with the **median** (28.0) | Age is skewed; the median is not distorted by extreme values the way the mean is |
| `Embarked` | Filled with the **mode** ('S') | It is a category, so the most frequent value is the sensible filler |
| `Name`, `Ticket`, `PassengerId` | Dropped | Free text and ID numbers carry no predictive signal |

Missing values after this step: **0**

### 3. Detect and remove outliers

Visualised `Age` and `Fare` with boxplots, then removed outliers using the **IQR rule**:

```
IQR   = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
```

| Column | Keep range | Rows removed |
|---|---|---|
| Fare | 0.00 – 65.63 | 116 |
| Age  | 4.00 – 52.00 | 67 |

Rows: **891 → 708**

**Before outlier removal**

![Boxplots before](images/boxplot_before.png)

**After outlier removal**

![Boxplots after](images/boxplot_after.png)

### 4. Encode categorical variables

| Column | Method | Result |
|---|---|---|
| `Sex` | Label encoding | male → 0, female → 1 |
| `Embarked` | One-hot encoding | `Embarked_Q`, `Embarked_S` |

Label encoding is safe for `Sex` because there are only two categories. `Embarked` needed
one-hot encoding - labelling C=0, Q=1, S=2 would have falsely implied that the ports have an
order, and the model would have treated S as "greater than" C. `drop_first=True` removes one
redundant column, since a row that is neither Q nor S must be C.

### 5. Feature scaling

Applied **standardization** (Z-score) with `StandardScaler`:

```
z = (x - mean) / standard_deviation
```

Scaled columns: `Age`, `Fare`, `SibSp`, `Parch`, `Pclass` - each now has mean ≈ 0 and
standard deviation ≈ 1.

`Survived` was left untouched because it is the target variable, and the 0/1 encoded
columns were left untouched because they are already on a comparable scale.

Standardization was chosen over min-max normalization because it is the general-purpose
default and does not compress the data into a fixed range.

### 6. Save

Exported the result to `cleaned_titanic.csv`.

---

## Result

| | Rows | Columns | Missing values | Text columns |
|---|---|---|---|---|
| **Raw** | 891 | 12 | 866 | 4 |
| **Cleaned** | 708 | 9 | 0 | 0 |

Final columns: `Survived`, `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked_Q`, `Embarked_S`

---

## Files in this repository

```
├── data_cleaning.ipynb      # Jupyter notebook - full workflow with outputs
├── data_cleaning.py         # same workflow as a runnable Python script
├── Titanic-Dataset.csv      # raw dataset
├── cleaned_titanic.csv      # cleaned output
├── images/
│   ├── boxplot_before.png
│   └── boxplot_after.png
└── README.md
```

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python data_cleaning.py
```

Or open `data_cleaning.ipynb` in Jupyter Notebook / Google Colab and run all cells.

---

## What I Learned

- The difference between mean, median and mode imputation, and when each one is appropriate
- Why label encoding is unsafe for categories that have no natural order
- How the IQR rule turns a visual boxplot judgement into a reproducible calculation
- Why unscaled features let large-magnitude columns dominate a model
- That preprocessing decisions are trade-offs - removing 183 outlier rows made the data
  cleaner but also discarded ~20% of the passengers, including most of the first-class fares