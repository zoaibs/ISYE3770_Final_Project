import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_excel('COLLEGE4.xls', engine='xlrd')

corr_matrix = df.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix[['SPEND']].sort_values(by='SPEND', ascending=False), 
            annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation of Variables with Educational Spending (SPEND)')
plt.show()

print(corr_matrix['SPEND'].sort_values(ascending=False))