# Diabetes Classification using K-Nearest Neighbors (KNN)

This project applies the K-Nearest Neighbors algorithm to predict whether a patient is diabetic or healthy based on two clinical features: Glucose and BMI.

The dataset used is the Pima Indians Diabetes Database, publicly available on Kaggle.

---

## Project Structure

```
DiabetesClassification-KNN/
├── knn_diabetes_en.ipynb       # Main notebook (English)
├── knn_diabetes_en.pdf         # PDF export of the notebook
├── diabetes.csv                # Dataset
├── knn_decision_boundary.png   # Decision boundary plot
├── knn_k_values.png            # Accuracy vs k plot
└── README.md
```

---

## Dataset

- **Source:** [Pima Indians Diabetes Database – Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Total samples:** 768
- **Features used:** Glucose, BMI
- **Target variable:** Outcome (1 = diabetic, 0 = healthy)

Only Glucose and BMI were selected as input features, as specified in the assignment. This also allows the decision boundary to be visualized in two dimensions.

---

## Methodology

**Preprocessing**

The dataset was split into 80% training and 20% test sets using stratified sampling to preserve the class ratio in both subsets. Since KNN relies on distance calculations, features were standardized using StandardScaler so that neither Glucose nor BMI dominates the distance metric.

**Model**

A KNeighborsClassifier with k = 3 was trained on the scaled training data. The Minkowski metric with p = 2 (equivalent to Euclidean distance) was used, which is the default in scikit-learn.

**Evaluation**

The model was evaluated on the held-out test set. Accuracy, a confusion matrix, and a full classification report (precision, recall, F1-score) were computed. Additionally, accuracy was measured for k values ranging from 1 to 20 to contextualize the choice of k = 3.

---

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy (k=3) | see notebook output |
| Features used | Glucose, BMI |
| Train / Test split | 80% / 20% |
| Scaling | StandardScaler |

---

## Visualizations

**Decision Boundary** — shows how the model separates the two classes in the Glucose-BMI feature space.

![Decision Boundary](knn_decision_boundary.png)

**Accuracy vs k** — shows how test accuracy changes as k increases from 1 to 20.

![K Values](knn_k_values.png)

---

## Requirements

```
pandas
numpy
matplotlib
scikit-learn
```

Install with:

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/RudblestThe2nd/DiabetesClassification-KNN-.git
cd DiabetesClassification-KNN-
```

2. Make sure `diabetes.csv` is in the same directory as the notebook.

3. Open the notebook:

```bash
jupyter notebook knn_diabetes_en.ipynb
```

4. Run all cells in order with Shift + Enter.

---

## Notes

- Standardization is a required step for KNN. Running the model without scaling will produce misleading results because Glucose values are on a much larger scale than BMI values.
- The scaler is fit only on the training set. The same fitted scaler is then applied to the test set to prevent data leakage.
- The decision boundary visualization is only possible because exactly two features are used.
