# Real Estate Buyer Intelligence

**Project:** Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence  
**Organizations named in the PRD:** Unified Mentor × Parcl Co. Limited

## Data integrity
The PRD was available, but the official buyer CSV was not found among the project files. The dashboard therefore launches with synthetic demo records so you can test all controls. These records are not Unified Mentor or Parcl customer data and must not be used as real project findings. Upload the official CSV in the sidebar. The original file is never overwritten.

## PRD functionality
- Data cleaning: missing-value handling, categorical normalization and duplicate client removal
- Feature encoding: One-Hot Encoding
- Scaling: StandardScaler for age and satisfaction
- Models: K-Means and Hierarchical/Agglomerative clustering
- Evaluation: Elbow/inertia and Silhouette Score
- Dashboard: segmentation, investor behaviour, geographic analysis and segment insights
- Interactive filters: country, region, acquisition purpose and client type
- Export: cleaned and clustered CSV

## Required CSV columns
`client_id, client_type, gender, country, region, date_of_birth, acquisition_purpose, loan_applied, referral_channel, satisfaction_score`

## Run on macOS
1. Extract the ZIP and open the folder in VS Code.
2. Open Terminal → New Terminal.
3. Run:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```
4. Upload the official CSV from the dashboard sidebar.

## Structure
```text
Real_Estate_Buyer_Segmentation/
├── app.py
├── requirements.txt
├── README.md
├── src/pipeline.py
├── data/raw/
└── outputs/
```

## Methodology
1. Drop duplicate `client_id` entries.
2. Parse `date_of_birth` and derive age.
3. Impute missing numeric values with median and categorical values with `Unknown`.
4. One-hot encode categorical features and standardize numeric features.
5. Fit K-Means or Agglomerative clustering.
6. Compare candidate K-Means values with inertia and silhouette score.
7. Interpret clusters using the fields actually present.

## Important limitation
The PRD's field list does not include income, property value, investment amount, number of units, or first-time-buyer history. Therefore this app does not claim to prove high-income/luxury investors, large investments, or first-time buyers. Treat those PRD personas as hypotheses unless additional verified fields are supplied. Geographic charts use the country and region values in the dataset.
