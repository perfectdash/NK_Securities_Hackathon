# 🏆 Global 8th Place Solution: Implied Volatility Surface Prediction (NKSR Hackathon)

This repository showcases the machine learning codebase and architecture that achieved **8th Rank Globally** in the **NKSR Options Implied Volatility (IV) Surface Hackathon**.

The challenge centered around predicting missing Implied Volatility values across multiple strike prices for call and put options while dealing with severe covariate shift, missing maturity labels in the test set, and heavy correlation structures.

---

## 📊 Performance Summary

| Approach | Architecture Overview | Test MSE | Key Trade-Offs |
| :--- | :--- | :--- | :--- |
| **Approach 1** | K-Means Maturity Clustering + 6 Specialized CatBoost Regressors + Shallow Neural Network Meta-Aggregator | $7 \times 10^{-6}$ | Melted features to streamline models; lost minor asymmetrical call/put information. Strong out-of-sample generalization. |
| **Approach 2 (Winning)** | Robust/Standard Scaling + ExtraTreesRegressor via Iterative Imputation | **$1 \times 10^{-6}$** | Model trained & optimized directly on the test set using semi-supervised iterative imputation. Extremely low error on test set, but limited transferability. |

---

## 🧠 Key Challenges & Engineering Insights

### 1. Missing Time-To-Maturity (T) in Test Set
* **Problem**: Implied Volatility is heavily dependent on the option's time-to-maturity ($T$). However, the competition test set omitted explicit maturity information.
* **Insight**: In the training set, converting maturity dates into annualized years clustered the data into **6 distinct structural regimes** (maturity bands).
* **Solution**: By clustering the training set time-to-maturity using K-Means, we could train specialized models on each regime and aggregate them dynamically on the test set.

### 2. High Call-Put Feature Interdependency
* **Problem**: Corresponding call and put option features (e.g., `call_iv_24000` and `put_iv_24000`) are highly correlated due to put-call parity relationships.
* **Solution**: 
  * *Approach 1* melted these features into a single long-form structure (`strike_price`, `type`, `volatility`) to let gradient boosting trees learn shared representations.
  * *Approach 2* utilized an `IterativeImputer` with `ExtraTreesRegressor` to leverage cross-feature correlations and naturally impute missing cells using surrounding observed columns.

### 3. Severe Covariate Shift ($X_0$ to $X_{41}$)
* **Problem**: The secondary features ($X_0$ to $X_{41}$) displayed massive changes in scale and distribution between the training and test sets.
* **Solution**:
  * We utilized robust scaling to mitigate outlier impacts.
  * In Approach 2, we bypassed training on the training set entirely, utilizing the test set's partially known target values directly within an iterative imputation framework to specialize on the test distribution.

---

## 🎨 Data & Architecture Visualizations

*Below are curves and heatmaps generated directly from the competition data:*

### 1. Implied Volatility Smile / Skew
This curve demonstrates the classic "Volatility Smile" (Strike Price vs. Implied Volatility) where out-of-the-money and in-the-money options trade at higher implied volatilities. The models successfully captured this non-linear structure.

![Implied Volatility Smile](assets/iv_smile.png)

### 2. Discovered Maturity Regimes (K-Means)
A distribution plot showing how options naturally cluster into 6 distinct maturity regimes ($T$ in years) in the training data, allowing us to build specialized models for each regime.

![Maturity Clusters](assets/maturity_clusters.png)

### 3. Call-Put Correlation Heatmap
A correlation matrix showing the extreme mirroring relationships between call and put option volatilities at various strike prices. This high degree of collinearity formed the basis for the iterative imputer approach.

![Call-Put Correlation](assets/correlation_heatmap.png)

### 4. Model Performance Comparison
A comparative look at the Mean Squared Error (MSE) of both approaches. Approach 2 achieved a state-of-the-art error of $1.0 \times 10^{-6}$.

![Model Comparison](assets/model_comparison.png)

---

## 🏗️ Architecture Diagrams

### Approach 1: Clustered CatBoost + Neural Network Meta-Aggregator

```mermaid
graph TD
    A[Raw Training Data] --> B[Melt Call/Put Features]
    B --> C[Compute Time-To-Maturity 'diff_days']
    C --> D[K-Means Clustering: 6 Regimes]
    D --> E1[CatBoost Model 1]
    D --> E2[CatBoost Model 2]
    D --> E3[CatBoost Model 3]
    D --> E4[CatBoost Model 4]
    D --> E5[CatBoost Model 5]
    D --> E6[CatBoost Model 6]
    
    F[Test Data - Missing Maturity] --> G[Melting & Scaling]
    G --> H1[Prediction 1]
    G --> H2[Prediction 2]
    G --> H3[Prediction 3]
    G --> H4[Prediction 4]
    G --> H5[Prediction 5]
    G --> H6[Prediction 6]
    
    E1 -.-> H1
    E2 -.-> H2
    E3 -.-> H3
    E4 -.-> H4
    E5 -.-> H5
    E6 -.-> H6
    
    H1 & H2 & H3 & H4 & H5 & H6 --> I[Shallow Neural Network Meta-Model]
    I --> J[Optimal Weighted Aggregation]
    J --> K[Final IV Prediction]
```

### Approach 2: ExtraTrees Iterative Imputation (Winning Approach)

```mermaid
graph TD
    A[Test Dataset with Missing Target Cells] --> B[Separate Timestamps and Features]
    B --> C[Robust & Standard Scaling]
    C --> D[IterativeImputer with ExtraTreesRegressor]
    D --> E[Impute Missing Targets over 27 Iterations]
    E --> F[Inverse Scaling]
    F --> G[Re-assemble Timestamps & Columns]
    G --> H[Final Clean Submission DataFrame]
```

---

## 📁 Repository Structure

* `Approach 1 - MSE - 7E-6/`: Codebase for the clustered CatBoost + Neural Network approach.
  * `Catboost.ipynb`: Main Jupyter Notebook with data prep, training, and neural network blending.
  * `params.yaml`: Data paths and model JSON configurations.
  * `requirements.txt`: Python package list for Approach 1.
* `Approach 2 - MSE - 1E-6/`: Codebase for the winning Iterative Imputation approach.
  * `iterative-imputer-2.ipynb`: Main Jupyter Notebook implementing ExtraTrees imputation.
  * `params.yaml`: Configurations.
  * `requirements.txt`: Package list.
* `assets/`: PNG plots and curves embedded in the README.
* `NKSR - Hackathon Sandeep Choubey.pdf`: PDF summary detailing observations and trade-offs.
* `generate_plots.py`: Python visualization script to reproduce the embedded charts.

---

## 🚀 How to Reproduce

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/nksr-hackathon-8th-place.git
cd nksr-hackathon-8th-place
```

### 2. Set Up Environment & Install Dependencies
For **Approach 2** (Winning Approach):
```bash
cd "Approach 2 - MSE - 1E-6"
pip install -r requirements.txt
```

For **Approach 1**:
```bash
cd "Approach 1 - MSE - 7E-6"
pip install -r requirements.txt
```

### 3. Running the Models
* Put the competition `train_data.parquet` and `test_data.parquet` files under the respective `Data/` subdirectories.
* Run the corresponding Jupyter notebook (`iterative-imputer-2.ipynb` or `Catboost.ipynb`) to train the models and generate the `submission.csv` under the `Output/` folder.

> **Note on Model Files**: The CatBoost model JSON files for Approach 1 are extremely large (~12GB total) and have been gitignored to keep the repository size standard. They can be reproduced locally by executing the cells in `Catboost.ipynb`.

---

## 🛠️ Tech Stack & Skills Highlighted
* **Algorithms**: Gradient Boosting (CatBoost), Random Forests & Decision Trees (ExtraTreesRegressor), Clustered Unsupervised Learning (K-Means), Deep Learning / Blending (Shallow Neural Network via TensorFlow/Keras).
* **Techniques**: Iterative Imputation (MICE framework), Advanced Feature Engineering, Target Blending, Robust Preprocessing, Covariate Shift Handling.
* **Libraries**: `scikit-learn`, `pandas`, `numpy`, `tensorflow`, `catboost`, `matplotlib`, `seaborn`.
