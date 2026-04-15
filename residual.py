import statsmodels.api as sm
import matplotlib.pyplot as plt
import scipy.stats as stats
import pandas as pd



df = pd.read_excel('COLLEGE4.xls', engine='xlrd')
print(df.head())


y = df['SPEND']

X = df[['SAT', 'RATIO', 'TOP10']]

X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(model.fittedvalues, model.resid)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Fitted Values (Predicted Spend)')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted')

plt.subplot(1, 2, 2)
stats.probplot(model.resid, dist="norm", plot=plt)
plt.title('Normal Q-Q Plot')

plt.tight_layout()
plt.show()