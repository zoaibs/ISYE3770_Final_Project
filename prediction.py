import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df = pd.read_excel('COLLEGE4.xls', engine='xlrd')
print(df.head())


y = df['SPEND']

X = df[['SAT', 'RATIO', 'TOP10']]

X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

print(model.summary())

hsu_stats = {'const': 1, 'SAT': 1100, 'RATIO': 10, 'TOP10': 50}
hsu_df = pd.DataFrame([hsu_stats])
hsu_df = hsu_df[X.columns] #ensures the order is const, TOP10, RATIO, SAT

# Get the prediction summary
prediction_obj = model.get_prediction(hsu_df)
pred_summary = prediction_obj.summary_frame(alpha=0.05)

print(pred_summary[['mean', 'obs_ci_lower', 'obs_ci_upper']])