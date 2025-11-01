# 🧬 Breast Cancer Classification (PyTorch)

This project trains and evaluates a neural network to classify breast cancer as **malignant** or **benign** using the **Breast Cancer Wisconsin (Diagnostic)** dataset.

---

## 📊 Dataset

- **Source:** [UCI Machine Learning Repository](<https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)>)
- **Samples:** 569
- **Features:** 30 numeric attributes
- **Target:** `M` (Malignant) / `B` (Benign)

Non-relevant columns such as `id` and `Unnamed: 32` are removed before training.

---

## 🧠 CancerDataset

A custom PyTorch Dataset that:

- Loads data from CSV
- Encodes target labels using `LabelEncoder`
- Normalizes features using `StandardScaler`
- Returns `(X, y)` as PyTorch tensors

---

## ⚙️ How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the main script

The script supports three actions: **train**, **test**, and **run**.  
Use the `--data` argument with `run` for predictions.

#### 🧠 Train the model

```bash
python main.py train
```

#### 🧪 Test the model

```bash
python main.py test
```

#### ⚡ Run a prediction

Provide JSON-formatted input data:

```bash
python main.py run --data "[1.2, 3.4, 2.1, 0.5, ...]"
```

---

## 🧩 Technologies Used

- **PyTorch** — Model training
- **scikit-learn** — Preprocessing (scaling, label encoding)
- **pandas** — Data manipulation
- **joblib** — Model persistence

---

## 🏁 License

This project is open-source under the **MIT License**.

**Author:** João Pedro  
**Dataset:** Breast Cancer Wisconsin (Diagnostic)
