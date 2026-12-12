# Customer Churn Prediction System

An interactive subscription analytics project built with Python, scikit-learn, and Streamlit. Enter a customer profile to estimate the chance of cancellation in the next 30 days. The evaluation tab compares logistic regression with a majority-class baseline.

## Run locally on Windows

Install Python 3.12, extract the project, and open PowerShell in the folder containing app.py and requirements.txt. These commands work without activating the virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Try a monthly customer with five active days and four support tickets. Change the contract to annual and compare the estimates while holding other inputs fixed.

## Data and method

The repository includes 4,000 fictional customer records generated with a fixed random seed. Each row represents one account at a prediction date. Inputs include tenure in months, monthly fee in USD, contract term, active days over the previous 30 days, and support tickets over the same period. A churn label of 1 represents cancellation over the following 30 days. The generator samples outcomes from an explicitly defined probability formula. No customer records or external downloads are needed.

A stratified split assigns 3,200 customers to training and 800 to evaluation. A scikit-learn pipeline fits numeric scaling and contract encoding on training rows. The app caches the fitted pipeline and flags profiles scoring at least 50%.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.660 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.738 | 0.663 | 0.463 | 0.545 | 0.772 |

At the default threshold, the model catches about 46% of simulated churners. About 66% of flagged customers churn. The synthetic label formula favors logistic regression. Applying this to a business would require historical customer snapshots and validation on a later cohort.

## Reproduce the results

Run these commands from the same PowerShell window. The first recreates the bundled CSV. The second prints the held-out metrics.

```powershell
.\.venv\Scripts\python.exe generate_data.py
.\.venv\Scripts\python.exe model.py
```

## Publish to GitHub

Create an empty repository named customer-churn-prediction on GitHub. Leave its README, license, and gitignore options unchecked. From the extracted folder run the commands below with Git installed. Replace YOUR-USERNAME with your GitHub username.

```powershell
git init -b main
git add .
git status
git commit -m "Add customer churn prediction app and evaluation"
git remote add origin https://github.com/YOUR-USERNAME/customer-churn-prediction.git
git push -u origin main
```

The included .gitignore excludes the virtual environment. After pushing, your GitHub repository should show this README, app.py, model.py, generate_data.py, requirements.txt, and the data folder at its root.
