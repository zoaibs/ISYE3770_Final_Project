import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df = pd.read_excel('COLLEGE4.xls', engine='xlrd')
print(df.head())

# plot_vars = ['SPEND', 'SAT', 'TOP10', 'ACCRATE', 'PHD', 'RATIO', 'GRADRATE', 'ALUMNI']

# fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 18))
# axes = axes.flatten()

# for i, var in enumerate(plot_vars):
#     # Using a swarmplot or a manual stacking method mimics the sample style better
#     # Swarmplot creates that "cluster of dots" look without overlapping
#     sns.swarmplot(x=df[var], ax=axes[i], color='tab:blue', size=4)
    
#     # Adding the box/frame style seen in the sample
#     axes[i].set_title(f'Dotplot of {var}')
#     axes[i].set_xlabel(var)
#     axes[i].set_yticks([])  # Remove Y-axis ticks to match the sample style
    
#     # Add the rectangular frame around the plot area
#     for spine in axes[i].spines.values():
#         spine.set_visible(True)

# plt.tight_layout()
# plt.show()

y = df['SPEND']

original = ['SAT', 'TOP10', 'ACCRATE', 'PHD', 'RATIO', 'GRADRATE', 'ALUMNI']
X = df[['TOP10', 'RATIO']]
#X = df[original]

X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

print(model.summary())

# def backward_elimination(data, target, significance_level=0.05):
#     features = data.columns.tolist()
#     while len(features) > 0:
#         features_with_constant = sm.add_constant(data[features])
#         p_values = sm.OLS(target, features_with_constant).fit().pvalues[1:] # ignore constant
#         max_p_value = p_values.max()
#         if max_p_value > significance_level:
#             excluded_feature = p_values.idxmax()
#             features.remove(excluded_feature)
#             print(f'Removing {excluded_feature} with p-value {max_p_value:.4f}')
#         else:
#             break
#     return features

# # Usage
# final_features = backward_elimination(df[['SAT', 'TOP10', 'ACCRATE', 'PHD', 'RATIO', 'GRADRATE', 'ALUMNI']], df['SPEND'])
# print(f'Final variables: {final_features}')

hsu_stats = {'const': 1, 'SAT': 1100, 'RATIO': 10, 'TOP10': 50} 
hsu_df = pd.DataFrame([hsu_stats])

prediction_obj = model.get_prediction(hsu_df)
pred_summary = prediction_obj.summary_frame(alpha=0.05)

print(pred_summary[['mean', 'obs_ci_lower', 'obs_ci_upper']])