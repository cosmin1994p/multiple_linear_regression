import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("diamonds.csv")

model = smf.ols(
    "price ~ carat + depth + table",
    data=df
).fit()

print(model.summary())