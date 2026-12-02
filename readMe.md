The demo covers:
- Multiple linear regression equation and coefficient interpretation;
- Descriptive statistics and correlation matrix;
- Coefficient of determination (R²) and adjusted R²;
- ANOVA table, F-test, critical value and p-value;
- Individual coefficient significance using Student's t-test;
- Confidence intervals;
- Predictions and residuals;
- Regression assumptions and multicollinearity.

### 1.Dataset – Diamond Price Prediction

We will use the publicly available Diamonds dataset, containing 53,940 observations and 10 variables, also distributed with the ggplot2 statistical package. It contains diamond prices, quality characteristics and physical measurements.

For this introductory analysis, we will select three numerical independent variables, avoiding categorical variable encoding for now.

Variable	Description				Role
price		Price in USD				Dependent variable (Y)
carat		Diamond weight in carats		Independent variable (X₁)
depth		Total depth percentage			Independent variable (X₂)
table		Top width relative to overall width (%)	Independent variable (X₃)

#### Data source 
https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv

### 2. Required python libraries:

`pip install pandas numpy matplotlib scipy statsmodels`


### 3. Interpretations: 

Indicator		Value			Interpretation
Observations		53,940			Number of observations
R²			0.853676		85.37% of price variability is explained by the model
Adjusted R²		0.853668		R² adjusted for the number of predictors
DF Model		3			Number of independent variables
DF Residual		53,936			n − k − 1
F-statistic		104,890.46		Overall statistical significance
Prob (F-statistic) 	≈ 0			Model is statistically significant
Residual standard error	1,526.09		Estimated standard deviation of errors




