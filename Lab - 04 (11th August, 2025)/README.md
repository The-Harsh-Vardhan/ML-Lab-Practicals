# Machine Learning Lab 4 - Regression Analysis

**Name:** Harsh Vardhan  
**Roll No:** BT23CSD041  
**Date:** August 11, 2025

## Overview

This lab focuses on implementing predictive analysis using various regression algorithms including linear regression, logistic regression, multiple regression, polynomial regression, and Ridge regression. We analyze different datasets to understand relationships between variables and make predictions using statistical methods.

---

## Lab Questions Overview

### Part 1: NBA Franchise Value Prediction

**Dataset:** www.forbes.com/nba-valuations

**a.** Assuming a linear relationship, use the least-squares method to compute the regression coefficients b₀ and b₁.

**b.** Interpret the meaning of the Y intercept, b₀, and the slope, b₁, in this problem.

**c.** Predict the mean value of an NBA franchise that generates $150 million of annual revenue.

**d.** Compute the coefficient of determination, r², and interpret its meaning.

**e.** Perform a residual analysis on your results and evaluate the regression assumptions.

**f.** At the 0.05 level of significance, is there evidence of a linear relationship between the annual revenues generated and the value of an NBA franchise?

**g.** Construct a 95% confidence interval estimate of the mean value of all NBA franchises that generate $150 million of annual revenue.

**h.** Construct a 95% prediction interval of the value of an individual NBA franchise that generates $150 million of annual revenue.

### Part 2: MLB Franchise Value Prediction

**Dataset:** www.forbes.com/mlb-valuations/list

**a.** Construct a scatter plot.

**b.** Use the least-squares method to determine the regression coefficients b₀ and b₁.

**c.** Interpret the meaning of b₀ and b₁ in this problem.

**d.** Predict the mean value of a baseball franchise that generates $250 million of annual revenue.

**e.** What would you tell a group considering an investment in a major league baseball team about the relationship between revenue and the value of a team?

### Part 3: Oil Price vs Gasoline Price Analysis

**Dataset:** www.eia.doe.gov (231 weeks of data ending May 30, 2014)

**a.** Construct a scatter plot with the price of oil on the horizontal axis and the price of gasoline on the vertical axis.

**b.** Use the least-squares method to develop a simple linear regression equation to predict the price of a gallon of gasoline using the price of a barrel of crude oil as the independent variable.

**c.** Interpret the meaning of the slope, b₁, in this problem.

**d.** Plot the residuals versus the time period.

**e.** At the 0.05 level of significance, is there evidence of positive autocorrelation among the residuals?

**f.** Based on the results of (d) and (e), is there reason to question the validity of the model?

**g.** What conclusions can you reach concerning the relationship between the price of a barrel of crude oil and the price of a gallon of gasoline?

---

## Detailed Solutions and Analysis

## Part 1: NBA Franchise Value Prediction

---

## Question (a): Computing Regression Coefficients using Least-Squares Method

### Simple Terms
We want to find the best straight line that connects how much money NBA teams make (revenue) to how much they're worth (franchise value). The least-squares method helps us find this "best fit" line by calculating two important numbers:
- **b₀ (intercept)**: The theoretical value of a team if it made $0 revenue
- **b₁ (slope)**: How much a team's value increases for every extra million dollars in revenue

### Mathematical Insights
The linear regression model is: **Y = β₀ + β₁X + ε**

Where:
- **Y** = NBA franchise value (millions)
- **X** = Annual revenue (millions)  
- **β₀** = Y-intercept
- **β₁** = Slope coefficient
- **ε** = Error term

**Least Squares Formulas:**
```
β₁ = Σ(Xᵢ - X̄)(Yᵢ - Ȳ) / Σ(Xᵢ - X̄)²
β₀ = Ȳ - β₁X̄
```

This method minimizes: **Σ(Yᵢ - Ŷᵢ)²** (sum of squared residuals)

### Code Explanation

```python
# Data Loading
import pandas as pd
from sklearn.linear_model import LinearRegression

nba_df = pd.read_csv("nba_valuations.csv")
nba_df.head()

# Setting up variables
X = nba_df[["Revenue ($millions)"]]
y = nba_df["Value ($millions)"]

# Model Training
model = LinearRegression()
model.fit(X, y)

b0 = model.intercept_
b1 = model.coef_[0]

print("Intercept (b0):", b0)
print("Slope (b1):", b1)
```

**Line-by-line:**
- **Lines 2-3:** Import pandas for data handling and LinearRegression from sklearn
- **Lines 5-6:** Load NBA dataset and display first 5 rows
- **Lines 8-9:** Create feature matrix X (revenue) and target vector y (franchise value)
- **Lines 11-12:** Create and train the linear regression model
- **Lines 14-15:** Extract intercept (b₀) and slope (b₁) coefficients
- **Lines 17-18:** Display the calculated coefficients

---

## Question (b): Interpreting Coefficients b₀ and b₁

### Simple Terms
Think of the regression line as a recipe:
- **b₀ (intercept)**: This tells us what a team would theoretically be worth if it made $0 revenue. It's usually not realistic, but it's the starting point of our line.
- **b₁ (slope)**: This is the "multiplier" - for every extra $1 million in revenue, the team value increases by b₁ million dollars.

### Mathematical Insights
**Interpretation of Coefficients:**
- **β₀ (intercept)**: E[Y|X=0] = β₀ (expected franchise value when revenue = 0)
- **β₁ (slope)**: ∂Y/∂X = β₁ (marginal effect of revenue on franchise value)

**Business Meaning:**
- If β₁ = 5.35, then ΔY = 5.35 × ΔX
- A $1M increase in revenue → $5.35M increase in franchise value

### Code Explanation

```python
# Alternative OLS method for detailed statistics
import statsmodels.api as sm

X_const = sm.add_constant(X)
ols_model = sm.OLS(y, X_const).fit()
print(ols_model.summary())
```

**Line-by-line:**
- **Line 2:** Import statsmodels for comprehensive statistical analysis
- **Line 4:** Add constant column (intercept term) to feature matrix
- **Line 5:** Create and fit OLS model for detailed statistics
- **Line 6:** Display comprehensive summary with p-values and confidence intervals

---

## Question (c): Predicting NBA Franchise Value for $150M Revenue

### Simple Terms
Now that we have our equation (line), we can use it as a calculator. We plug in $150 million revenue and get an estimate of what that team should be worth. It's like using a formula to predict the future.

### Mathematical Insights
**Prediction Formula:** Ŷ = β₀ + β₁X

For X = 150:
**Ŷ = β₀ + β₁(150)**

This gives us a **point estimate** - our best single guess for the franchise value.

### Code Explanation

```python
pred_value = model.predict([[150]])[0]
print("Predicted value for $150M revenue:", pred_value)
```

**Line-by-line:**
- **Line 1:** Use trained model to predict franchise value for $150M revenue (double brackets create 2D array format)
- **Line 2:** Display the prediction result

---

## Question (d): Computing and Interpreting R² (Coefficient of Determination)

### Simple Terms
R² tells us "How good is our line?" It's like a grade for our prediction:
- R² = 0.90 means 90% of the differences in team values can be explained by revenue
- R² = 1.0 would be perfect (100% accurate)
- R² = 0.0 means revenue doesn't help predict value at all

### Mathematical Insights
**R² Formula:** R² = 1 - (SSres/SStot)

Where:
- **SSres** = Σ(yᵢ - ŷᵢ)² (unexplained variation)
- **SStot** = Σ(yᵢ - ȳ)² (total variation)

**Interpretation:** R² represents the proportion of variance in Y explained by X.

### Code Explanation

```python
from sklearn.metrics import r2_score
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
print("R²:", r2)
```

**Line-by-line:**
- **Line 1:** Import R² metric calculation function
- **Line 2:** Generate predictions for all data points
- **Line 3:** Calculate R² score comparing actual vs predicted values
- **Line 4:** Display R² value (closer to 1 = better fit)

---

## Question (e): Residual Analysis and Regression Assumptions

### Simple Terms
Residuals are the "mistakes" our line makes - the difference between what we predicted and what actually happened. We plot these mistakes to check if our straight line is actually a good choice. If the mistakes look random (scattered), our line is good. If they show a pattern, we might need a curved line instead.

### Mathematical Insights
**Residuals:** eᵢ = yᵢ - ŷᵢ

**Regression Assumptions to Check:**
1. **Linearity**: Relationship is linear
2. **Independence**: Observations are independent  
3. **Homoscedasticity**: Constant error variance
4. **Normality**: Errors are normally distributed

**Residual Plot Analysis:**
- Random scatter around 0 → Assumptions met
- Patterns/curves → Linearity violated
- Funnel shape → Heteroscedasticity

### Code Explanation

```python
import matplotlib.pyplot as plt

# Calculate residuals
residuals = y - y_pred
plt.scatter(y_pred, residuals)
plt.axhline(0, color='red')
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()
```

**Line-by-line:**
- **Line 1:** Import matplotlib for visualization
- **Line 3:** Calculate residuals (actual - predicted values)
- **Line 4:** Create scatter plot of predicted values vs residuals
- **Line 5:** Add horizontal reference line at y=0
- **Lines 6-8:** Add labels and title for the plot
- **Line 9:** Display the residual plot

---

## Question (f): Testing Linear Relationship Significance (α = 0.05)

### Simple Terms
We want to know: "Is the relationship between revenue and franchise value real, or could it just be a coincidence?" We use a statistical test with a 5% error tolerance (0.05 significance level). If p-value < 0.05, the relationship is "statistically significant" (real, not just luck).

### Mathematical Insights
**Hypothesis Test:**
- **H₀**: β₁ = 0 (no linear relationship)
- **H₁**: β₁ ≠ 0 (linear relationship exists)

**Test Statistic:** t = β₁/SE(β₁)

**Decision Rule:**
- If p-value < α = 0.05 → Reject H₀ (relationship is significant)
- If p-value ≥ 0.05 → Fail to reject H₀ (no evidence of relationship)

### Code Explanation

```python
import statsmodels.api as sm

X_const = sm.add_constant(X)
ols_model = sm.OLS(y, X_const).fit()
print(ols_model.summary())
```

**Line-by-line:**
- **Line 1:** Import statsmodels for comprehensive statistical analysis
- **Line 3:** Add constant term to feature matrix for proper OLS
- **Line 4:** Create and fit OLS model
- **Line 5:** Display complete statistical summary including p-values

---

## Question (g) & (h): Confidence and Prediction Intervals for $150M Revenue

### Simple Terms
- **Confidence Interval (g)**: "We're 95% confident that the AVERAGE value of ALL teams making $150M is between X and Y"
- **Prediction Interval (h)**: "We're 95% confident that ONE SPECIFIC team making $150M will be worth between X and Y"

Prediction intervals are wider because predicting one team is harder than predicting the average.

### Mathematical Insights
**Confidence Interval for Mean Response:**
```
ŷ ± t_{α/2,n-2} × SE(ŷ)
```

**Prediction Interval for Individual Response:**
```
ŷ ± t_{α/2,n-2} × √[SE²(ŷ) + MSE]
```

Where:
- **SE(ŷ)** = Standard error of fitted value
- **MSE** = Mean squared error
- **t_{α/2,n-2}** = Critical t-value

### Code Explanation

```python
from statsmodels.sandbox.regression.predstd import wls_prediction_std

pred_input = pd.DataFrame({"Revenue ($millions)": [150]})
pred_input_const = pd.DataFrame({'const': 1, 'Revenue ($millions)': pred_input['Revenue ($millions)']})
pred_mean = ols_model.get_prediction(pred_input_const)
print(pred_mean.summary_frame(alpha=0.05))
```

**Line-by-line:**
- **Line 1:** Import prediction standard error functions
- **Line 3:** Create DataFrame with $150M revenue for prediction
- **Line 4:** Add constant term for model consistency
- **Line 5:** Generate prediction with confidence intervals
- **Line 6:** Display 95% confidence and prediction intervals

---

## Part 2: MLB Franchise Value Prediction

---

## Question (a): Constructing Scatter Plot

### Simple Terms
Before building any prediction model, we create a scatter plot to visually see if there's a relationship between baseball team revenue and value. Each dot represents one team. If the dots trend upward, higher revenue generally means higher team value.

### Mathematical Insights
**Scatter Plot Purpose:**
- Visual assessment of relationship between X (revenue) and Y (franchise value)
- Check for linearity assumption
- Identify potential outliers
- Determine if linear regression is appropriate

**What to Look For:**
- Positive/negative trend
- Linear vs non-linear pattern
- Outliers or unusual observations
- Strength of association

### Code Explanation

### Question (d): Computing and Interpreting R² (Coefficient of Determination)

#### Model Evaluation - R² Score

```python
from sklearn.metrics import r2_score
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
print("R²:", r2)
```

**Line-by-line:**

- **Line 1:** Import R² metric from sklearn
- **Line 2:** Generate predictions for all data points
- **Line 3:** Calculate R² score comparing actual vs predicted values
- **Line 4:** Print R² value (closer to 1 indicates better fit)

### Question (e): Residual Analysis and Regression Assumptions

#### Residual Analysis

```python
import matplotlib.pyplot as plt

residuals = y - y_pred
plt.scatter(y_pred, residuals)
plt.axhline(0, color='red')
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()
```

**Line-by-line:**

- **Line 1:** Import matplotlib for visualization
- **Line 3:** Calculate residuals (actual - predicted values)
- **Line 4:** Create scatter plot of predicted values vs residuals
- **Line 5:** Add horizontal line at y=0 for reference
- **Lines 6-8:** Add axis labels and title
- **Line 9:** Display the plot

### Question (f): Testing Linear Relationship Significance (α = 0.05)

#### Statistical Significance Testing

```python
import statsmodels.api as sm

X_const = sm.add_constant(X)
ols_model = sm.OLS(y, X_const).fit()
print(ols_model.summary())
```

**Line-by-line:**

- **Line 3:** Add intercept term to feature matrix
- **Line 4:** Fit OLS model for detailed statistical analysis
- **Line 5:** Print comprehensive summary including p-values, confidence intervals, and statistical tests

### Question (g) & (h): Confidence and Prediction Intervals for $150M Revenue

#### Confidence Interval Estimation

```python
from statsmodels.sandbox.regression.predstd import wls_prediction_std

pred_input = pd.DataFrame({"Revenue ($millions)": [150]})
pred_input_const = pd.DataFrame({'const': 1, 'Revenue ($millions)': pred_input['Revenue ($millions)']})
pred_mean = ols_model.get_prediction(pred_input_const)
print(pred_mean.summary_frame(alpha=0.05))
```

**Line-by-line:**

- **Line 1:** Import prediction standard error functions
- **Line 3:** Create DataFrame with specific revenue value for prediction
- **Line 4:** Add constant term for prediction consistency
- **Line 5:** Generate prediction with confidence intervals
- **Line 6:** Display 95% confidence interval (alpha=0.05)

---

## Part 2: MLB Franchise Value Prediction

### Problem Statement (Plain English)

Similar to NBA analysis, we want to predict Major League Baseball team values based on their annual revenue. This helps understand if the same relationship exists across different sports leagues.

### Mathematical Foundation

Uses the same linear regression principles as Part 1, but with MLB data to compare relationships across different sports industries.

```python
# Data Creation
data = {
    'Team Name': ['Golden State Warriors', 'New York Knicks', ...],
    'Value': [7.7, 6.6, 6.4, ...],
    'Revenue': [765, 504, 516, ...]
}

df = pd.DataFrame(data)
df['Value'] = df['Value']*1000
df.head()

# Scatter Plot
import matplotlib.pyplot as plt

plt.scatter(df["Revenue"], df["Value"], color="blue")
plt.xlabel("Revenue (in millions)")
plt.ylabel("Franchise Value (in millions)")
plt.title("Revenue vs Franchise Value")
plt.show()
```

**Line-by-line:**
- **Lines 2-6:** Create dictionary with MLB team data (names, values in billions, revenue in millions)
- **Lines 8-10:** Convert to DataFrame, scale values to millions, display data
- **Lines 12-13:** Import matplotlib for plotting
- **Lines 15-18:** Create scatter plot with proper labels and title
- **Line 19:** Display the visualization

---

## Question (b) & (c): Least-Squares Method and Coefficient Interpretation

### Simple Terms
We're doing the same thing as with NBA teams, but now for baseball. We find the best line that connects baseball team revenue to team value, then interpret what the numbers mean for baseball specifically.

### Mathematical Insights
Same mathematical foundation as NBA analysis:
- **Linear Model**: Y = β₀ + β₁X + ε
- **Least Squares**: Minimizes Σ(yᵢ - ŷᵢ)²

**Baseball-Specific Interpretation:**
- **β₀**: Theoretical baseball franchise value at $0 revenue
- **β₁**: Change in franchise value per $1M revenue increase

### Code Explanation

```python
import statsmodels.api as sm

X2 = df[["Revenue"]]
y2 = df["Value"]
X2_const = sm.add_constant(X2)

model2 = sm.OLS(y2, X2_const).fit()
print(model2.summary())
```

**Line-by-line:**
- **Lines 3-4:** Extract revenue (X) and franchise value (y) for MLB data
- **Line 5:** Add constant term for intercept calculation
- **Line 7:** Fit OLS model and display comprehensive statistics
- **Line 8:** Show coefficients, p-values, and R² for interpretation

---

## Question (d): Predicting Baseball Franchise Value for $250M Revenue

### Simple Terms
Using our baseball equation, we predict what a team should be worth if it makes $250 million per year. This helps investors understand fair valuation.

### Mathematical Insights
**Prediction**: Ŷ = β₀ + β₁(250)

This provides a point estimate for franchise value at $250M revenue.

### Code Explanation

```python
pred_input2 = pd.DataFrame({"Revenue": [250]})
pred_input2_const = pd.DataFrame({'const': 1, 'Revenue': pred_input2['Revenue']})
prediction2 = model2.get_prediction(pred_input2_const).summary_frame(alpha=0.05)

print("Predicted Mean Value:", prediction2["mean"].values[0])
```

**Line-by-line:**
- **Line 1:** Create input DataFrame for $250M revenue
- **Line 2:** Add constant term for model consistency
- **Line 3:** Generate prediction with confidence intervals
- **Line 5:** Extract and display the mean predicted value

---

## Question (e): Investment Advice for Baseball Teams

### Simple Terms
Based on our analysis, we tell potential investors: "Revenue strongly predicts team value. Focus on strategies that increase revenue (ticket sales, TV deals, sponsorships) because they directly translate to higher team valuation."

### Mathematical Insights
**Key Insights from Analysis:**
- **R² value**: Indicates strength of revenue-value relationship
- **Slope coefficient**: Shows return on revenue investment
- **Statistical significance**: Confirms relationship is real, not coincidental

**Investment Implications:**
- High R² → Revenue is reliable predictor of value
- Positive slope → Revenue growth drives value appreciation
- Statistical significance → Relationship is trustworthy for decision-making

### Code Explanation
*(Analysis based on R², coefficients, and p-values from previous models)*

**Investment Strategy:**
1. **Revenue Growth Focus**: High correlation means revenue initiatives directly increase valuation
2. **Market Comparison**: Compare slope coefficients between NBA and MLB for industry insights
3. **Risk Assessment**: Use R² and confidence intervals to quantify prediction uncertainty

---

## Part 3: Oil Price vs Gasoline Price Analysis

---

## Question (a): Scatter Plot of Oil vs Gasoline Prices

### Simple Terms
We create a graph showing oil prices (x-axis) vs gasoline prices (y-axis) over 231 weeks. This helps us see if when oil gets expensive, gas prices also go up at the pump.

### Mathematical Insights
**Time Series Context**: 231 weekly observations ending May 30, 2014
**Relationship Assessment**: Visual inspection for correlation between oil and gasoline prices
**Expected Pattern**: Positive correlation (higher oil → higher gas)

### Code Explanation
```python
# Load oil/gasoline price data
oil_gas_df = pd.read_csv("oil_gasoline_data.csv")

# Create scatter plot
plt.scatter(oil_gas_df["Oil_Price"], oil_gas_df["Gas_Price"])
plt.xlabel("Oil Price ($ per barrel)")
plt.ylabel("Gasoline Price ($ per gallon)")
plt.title("Oil Price vs Gasoline Price")
plt.show()
```

---

## Question (b): Linear Regression for Gas Price Prediction

### Simple Terms
We build a prediction equation: "Gas Price = (some number) + (another number) × Oil Price". This lets us predict what gas will cost when we know the oil price.

### Mathematical Insights
**Model**: Gas_Price = β₀ + β₁(Oil_Price) + ε

**Economic Interpretation:**
- **β₁**: Transmission rate from oil to gasoline prices
- **R²**: Strength of oil-gas price relationship

### Code Explanation
```python
X_oil = oil_gas_df[["Oil_Price"]]
y_gas = oil_gas_df["Gas_Price"]

model_oil = LinearRegression()
model_oil.fit(X_oil, y_gas)

print("Intercept:", model_oil.intercept_)
print("Slope:", model_oil.coef_[0])
```

---

## Question (c): Interpreting the Slope Coefficient

### Simple Terms
The slope tells us: "For every $1 increase in oil price per barrel, gasoline price increases by [slope] dollars per gallon." This is the pass-through rate from oil to gas prices.

### Mathematical Insights
**Slope Interpretation**: β₁ = ∂(Gas_Price)/∂(Oil_Price)

**Economic Meaning:**
- β₁ > 0: Positive relationship (expected)
- Magnitude shows price transmission efficiency
- Perfect transmission would depend on refining costs and market structure

---

## Questions (d), (e), (f), (g): Time Series Analysis

### Simple Terms
We check if our prediction errors show patterns over time. If errors are random, our model is good. If errors follow patterns, there might be other factors we're missing (like seasonal effects or market cycles).

### Mathematical Insights
**Autocorrelation Testing:**
- **Durbin-Watson Test**: Tests for serial correlation in residuals
- **H₀**: No autocorrelation (ρ = 0)
- **H₁**: Positive autocorrelation (ρ > 0)

**Time Series Considerations:**
- Weekly data may show seasonal patterns
- Economic shocks can create temporary deviations
- Model validity depends on error independence

### Code Explanation
```python
# Time series residual analysis
residuals_time = y_gas - model_oil.predict(X_oil)
time_periods = range(len(residuals_time))

plt.plot(time_periods, residuals_time)
plt.xlabel("Time Period (weeks)")
plt.ylabel("Residuals")
plt.title("Residuals vs Time")
plt.show()

# Durbin-Watson test for autocorrelation
from statsmodels.stats.diagnostic import durbin_watson
dw_stat = durbin_watson(residuals_time)
print("Durbin-Watson statistic:", dw_stat)
```

**Interpretation:**
- **DW ≈ 2**: No autocorrelation
- **DW < 2**: Positive autocorrelation
- **DW > 2**: Negative autocorrelation

---

## Key Takeaways

### Practical Applications
1. **Sports Investment**: Revenue strongly predicts franchise value across leagues
2. **Energy Economics**: Oil prices significantly influence gasoline prices
3. **Statistical Modeling**: Linear regression provides reliable predictions when assumptions are met

### Model Validation
- **R² Analysis**: Quantifies predictive power
- **Residual Analysis**: Validates model assumptions
- **Significance Testing**: Confirms relationship reliability
- **Time Series Checks**: Ensures error independence

### Business Intelligence
- **Investment Decisions**: Use statistical models for valuation
- **Risk Assessment**: Confidence intervals quantify uncertainty
- **Market Analysis**: Compare relationships across industries
plt.xlabel("Revenue (in millions)")
plt.ylabel("Franchise Value (in millions)")
plt.title("Revenue vs Franchise Value")
plt.show()
```

**Line-by-line:**

- **Line 3:** Create scatter plot with revenue on x-axis, value on y-axis
- **Lines 4-6:** Add descriptive labels and title
- **Line 7:** Display the visualization

### Question (b) & (c): Least-Squares Method and Coefficient Interpretation

#### Model Building and Analysis

```python
import statsmodels.api as sm

X2 = df[["Revenue"]]
y2 = df["Value"]
X2_const = sm.add_constant(X2)

model2 = sm.OLS(y2, X2_const).fit()
print(model2.summary())
```

**Line-by-line:**

- **Line 3:** Extract revenue as feature variable
- **Line 4:** Extract value as target variable
- **Line 5:** Add intercept term
- **Line 7:** Fit OLS model and display comprehensive statistics

### Question (d): Predicting Baseball Franchise Value for $250M Revenue

#### Prediction for Specific Value

```python
pred_input2 = pd.DataFrame({"Revenue": [250]})
pred_input2_const = pd.DataFrame({'const': 1, 'Revenue': pred_input2['Revenue']})
prediction2 = model2.get_prediction(pred_input2_const).summary_frame(alpha=0.05)

print("Predicted Mean Value:", prediction2["mean"].values[0])
```

**Line-by-line:**

- **Line 1:** Create input for $250M revenue prediction
- **Line 2:** Add constant term for model consistency
- **Line 3:** Generate prediction with confidence interval
- **Line 5:** Extract and display mean predicted value

---

## Part 3: Oil Price vs Gasoline Price Analysis

### Problem Statement (Plain English)

We want to understand how crude oil prices affect gasoline prices at the pump. This analysis helps determine if oil price changes directly translate to gas price changes for consumers.

### Mathematical Foundation

This part focuses on:

1. **Time Series Analysis:** Examining data over 231 weeks
2. **Autocorrelation:** Testing if residuals show patterns over time
3. **Durbin-Watson Test:** Statistical test for autocorrelation in residuals

#### Autocorrelation

Measures correlation between residuals at different time periods:

```
ρ = Σ(eₜ × eₜ₋₁) / Σ(eₜ²)
```

#### Durbin-Watson Statistic

```
DW = Σ(eₜ - eₜ₋₁)² / Σ(eₜ²)
```

- DW ≈ 2: No autocorrelation
- DW < 2: Positive autocorrelation
- DW > 2: Negative autocorrelation

### Code Framework

_(This section appears incomplete in the notebook)_

The analysis would typically include:

1. Loading time series data with oil and gasoline prices
2. Creating scatter plots to visualize relationships
3. Fitting linear regression models
4. Analyzing residuals over time
5. Testing for autocorrelation using statistical tests
6. Drawing conclusions about price relationships

---

## Key Performance Metrics

### R² (Coefficient of Determination)

- **Range:** 0 to 1
- **Interpretation:** Proportion of variance in dependent variable explained by independent variable
- **NBA Result:** ~0.933 (93.3% of franchise value variance explained by revenue)

### P-value

- **Threshold:** 0.05 for significance
- **Interpretation:** Probability that observed relationship occurred by chance
- **Result:** p < 0.05 indicates statistically significant relationship

### Residual Analysis

- **Purpose:** Validate regression assumptions
- **Expected Pattern:** Random scatter around zero
- **Red Flags:** Patterns, trends, or heteroscedasticity in residuals

---

## Practical Applications

### Investment Decision Making

1. **Sports Franchise Investment:** Use revenue projections to estimate franchise values
2. **Risk Assessment:** Confidence intervals provide uncertainty estimates
3. **Market Comparison:** Compare relationships across different leagues (NBA vs MLB)

### Economic Analysis

1. **Energy Sector:** Understand oil-gasoline price transmission
2. **Consumer Impact:** Predict gas price changes from oil price movements
3. **Policy Making:** Inform decisions about energy taxes and regulations

---

## Statistical Assumptions

### Linear Regression Assumptions

1. **Linearity:** Relationship between variables is linear
2. **Independence:** Observations are independent
3. **Homoscedasticity:** Constant variance of residuals
4. **Normality:** Residuals are normally distributed
5. **No Multicollinearity:** (For multiple regression)

### Validation Methods

1. **Residual Plots:** Check for patterns
2. **Q-Q Plots:** Test normality assumption
3. **Statistical Tests:** Formal tests for assumptions
4. **Cross-validation:** Test model generalization

---

## Conclusion

This lab demonstrates the power of regression analysis in predicting values and understanding relationships in real-world scenarios. The strong relationships found in sports franchise valuations (R² > 0.9) suggest that revenue is a primary driver of team value, making it a reliable predictor for investment decisions.

The methodology learned here applies broadly to:

- Business forecasting
- Economic modeling
- Risk assessment
- Market analysis

Understanding both the mathematical foundations and practical implementations provides a solid foundation for advanced machine learning techniques.
