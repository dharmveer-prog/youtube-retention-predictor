# YouTube Audience Retention Predictor

## 📌 Project Overview
Predicting audience drop-off is critical for long-form narrative content, such as movie recaps and thriller breakdowns. This project utilizes an XGBoost machine learning pipeline to predict the **Average View Percentage** of a YouTube video based on engagement rates, video duration, and traffic sources. 

Instead of relying on uncorrelated, noisy public datasets, this project utilizes a custom data generation pipeline that mathematically links a hidden "Quality Score" to engagement metrics, simulating realistic human viewing behaviors and attention decay.

## 🛠️ Tech Stack
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** XGBoost (`XGBRegressor`), Scikit-Learn
* **Environment:** Jupyter Notebook

## 🧠 Approach & Methodology

### 1. Data Engineering & Synthetic Generation
Real YouTube retention data is protected by strict API limits. To train the model, a highly correlated synthetic dataset (5,000 records) was engineered using a Latent Variable approach:
* **Non-Linear Decay:** Base retention naturally drops as video duration increases.
* **Traffic Source Variance:** Search-driven traffic yields higher baseline retention than External or Browse traffic.
* **Irreducible Error:** A calculated margin of Gaussian noise was injected into the target variable to simulate the unpredictable, chaotic nature of human attention spans on social media.

### 2. Feature Engineering
Raw counts (e.g., `Likes = 5,000`) skew decision trees because they reflect total volume, not user behavior. The raw data was transformed into actionable ML features:
* **Per-View Ratios:** Converted raw totals into `like_rate`, `comment_rate`, and `share_rate`.
* **Log Transformations:** Applied `np.log1p()` to video duration to capture the exponential decay curve of audience attention.
* **One-Hot Encoding:** Converted categorical `Traffic_Source` data into binary features.

### 3. Model Architecture
An **XGBoost Regressor** was selected due to its superior performance on tabular data.
* **Objective Function:** The model optimizes for `reg:absoluteerror` (Mean Absolute Error) rather than Squared Error. This prevents the model from aggressively warping its logic to account for random viral outliers (e.g., a video with a freak 95% retention rate).
* **Hyperparameters:** Configured with 300 estimators, a 0.03 learning rate, and a max depth of 5 to prevent overfitting.

## 📊 Results & Evaluation
* **Mean Absolute Error (MAE):** `6.62%`
* **Conclusion:** The model successfully predicts average view percentage within ~6.6 percentage points of accuracy. This MAE sits in the ideal target zone for behavioral data—proving the algorithm successfully isolated the underlying mathematical patterns (traffic source correlations, engagement rates) while correctly respecting the irreducible variance of real-world human behavior.

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install pandas numpy xgboost scikit-learn`
3. Run `generate_real_data.py` to create the correlated dataset.
4. Execute all cells in `Retention_Predictor.ipynb` to train and evaluate the model.