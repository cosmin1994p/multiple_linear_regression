import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from pathlib import Path

# 1. Load and explore data (local copy or public online CSV)
local = Path(__file__).with_name('diamonds.csv')
url = 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv'
df = pd.read_csv(local if local.exists() else url)
df = df[['price', 'carat', 'depth', 'table']].dropna()
print('\nDATA\n', df.head())
print('\nDESCRIPTIVE STATISTICS\n', df.describe().round(3))
print('\nCORRELATIONS\n', df.corr().round(3))

# 2. Estimate OLS model
model = smf.ols('price ~ carat + depth + table', data=df).fit()
print('\nREGRESSION SUMMARY\n', model.summary())

# 3. ANOVA: overall regression versus intercept-only model
n = int(model.nobs)
k = int(model.df_model)
ssr = model.ess
sse = model.ssr
sst = model.centered_tss
msr = ssr / k
mse = sse / model.df_resid
anova = pd.DataFrame({'SS': [ssr, sse, sst],
                      'df': [k, int(model.df_resid), n-1],
                      'MS': [msr, mse, np.nan],
                      'F': [model.fvalue, np.nan, np.nan],
                      'p-value': [model.f_pvalue, np.nan, np.nan]},
                     index=['Regression', 'Residual', 'Total'])
print('\nANOVA (overall model)\n', anova.to_string())
print('\nPartial tests for each predictor (Type II ANOVA)\n', anova_lm(model, typ=2))
alpha = 0.05
print('F critical:', stats.f.ppf(1-alpha, k, model.df_resid))
print('t critical (+/-):', stats.t.ppf(1-alpha/2, model.df_resid))
print('Residual standard error:', np.sqrt(mse))

# 4. Coefficients and individual tests
coef = pd.DataFrame({'Coefficient': model.params, 'Std error': model.bse,
                     't statistic': model.tvalues, 'p-value': model.pvalues,
                     'CI lower': model.conf_int()[0], 'CI upper': model.conf_int()[1]})
coef['Significant at 5%'] = coef['p-value'] < alpha
print('\nCOEFFICIENT TESTS\n', coef.to_string())

# 5. Predictions and residuals
print("------------------------")
print("Predictions and residuals")
new = pd.DataFrame({'carat': [1.0], 'depth': [61.0], 'table': [57.0]})
print('\nNEW DIAMOND PREDICTION\n', model.get_prediction(new).summary_frame(alpha=alpha))
df = df.assign(predicted=model.fittedvalues, residual=model.resid)
print('\nFIRST FIVE RESIDUALS\n', df[['price','predicted','residual']].head())

# 6. Model diagnostics
X = model.model.exog
vif = pd.Series([variance_inflation_factor(X, i) for i in range(1, X.shape[1])], index=model.model.exog_names[1:])
print('\nVIF\n', vif)
_, bp_p, _, _ = het_breuschpagan(model.resid, X)
print('Breusch-Pagan p-value:', bp_p)
print('Jarque-Bera p-value:', stats.jarque_bera(model.resid).pvalue)
print('\nHC3 ROBUST COEFFICIENT TESTS\n', model.get_robustcov_results(cov_type='HC3').summary().tables[1])

# 7. Compare with simple regression
simple = smf.ols('price ~ carat', data=df).fit()
print('\nMODEL COMPARISON\n', pd.DataFrame({'R2': [simple.rsquared, model.rsquared], 'Adjusted R2': [simple.rsquared_adj, model.rsquared_adj]}, index=['Simple', 'Multiple']))

# 8. Visual diagnostics
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ax[0,0].scatter(df.price, df.predicted, s=5, alpha=.12)
lo, hi = min(df.price.min(), df.predicted.min()), max(df.price.max(), df.predicted.max())
ax[0,0].plot([lo,hi], [lo,hi], 'k--')
ax[0,0].set(xlabel='Actual price ($)', ylabel='Fitted price ($)', title='Actual vs fitted')
ax[0,1].scatter(df.predicted, df.residual, s=5, alpha=.12)
ax[0,1].axhline(0, color='black', linestyle='--')
ax[0,1].set(xlabel='Fitted price ($)', ylabel='Residual ($)', title='Residuals vs fitted')
ax[1,0].hist(df.residual, bins=60, edgecolor='white')
ax[1,0].set(xlabel='Residual ($)', ylabel='Frequency', title='Residual distribution')
sm.qqplot(model.resid, line='s', ax=ax[1,1])
ax[1,1].set_title('Normal Q-Q plot')
fig.tight_layout()
fig.savefig(Path(__file__).with_name('regression_diagnostics.png'), dpi=150)
plt.show()
