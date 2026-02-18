import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. Load Data
# ==========================================
stock = 'AAPL' # You can change this to 'AAPL'
df = yf.download(stock, period="800d")

# Fix yfinance MultiIndex columns (removes the 'MSFT' level from column names)
df.columns = df.columns.get_level_values(0)

# ==========================================
# 2. Preprocessing & Feature Engineering
# ==========================================
# Handle missing values
df.dropna(inplace=True)

# Extract Date-based features
df.index = pd.to_datetime(df.index)
df['Day'] = df.index.dayofweek
df['Month'] = df.index.month
df['Quarter'] = df.index.quarter

# Create the Target: Predict tomorrow's Close price using today's data
# df['Prediction'] = df['Close'].shift(-1)

df[['Pred_Open','Pred_High','Pred_Low','Pred_Close']] = df[['Open','High','Low','Close']].shift(-1)


# Drop the last row because it will have a NaN in the Prediction column
df.dropna(inplace=True)

# ==========================================
# 3. Data Analysis (Visualizations)
# ==========================================
# Correlation Heatmap
plt.figure(figsize=(10, 8))
correlations = df.corr()
sns.heatmap(correlations, annot=True, cmap='coolwarm', fmt=".2f")
plt.title(f"Correlation Heatmap: {stock} Features")
plt.show()

# Scatter Plot: Relationship between Today's Close and Tomorrow's Prediction
plt.figure(figsize=(8, 5))
plt.scatter(df['Close'], df['Pred_Close'], alpha=0.5)
plt.xlabel("Today's Close Price")
plt.ylabel("Tomorrow's Predicted Price")
plt.title("Relationship: Today vs Tomorrow")
plt.show()

# ==========================================
# 4. Train-Test Split (Chronological)
# ==========================================
# Using standard price features and time features
features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Day', 'Month']
X = df[features]
# y = df['Prediction']
y = df[['Pred_Open','Pred_High','Pred_Low','Pred_Close']]


split_index = int(len(df) * 0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

print(f"Training on {len(X_train)} days, Testing on {len(X_test)} days.")

# ==========================================
# 5. Model Training (Linear Regression)
# ==========================================
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
predictions = model.predict(X_test)

# ==========================================
# 6. Results Visualization
# ==========================================
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test.values, label="Actual Price", color='green', alpha=0.7)
plt.plot(y_test.index, predictions, label="Predicted Price", color="red", linestyle='--')
plt.title(f"Linear Regression: Actual vs Predicted ({stock})")
plt.legend()
plt.show()

# ==========================================
# 7. Test on Most Recent Data
# ==========================================
# Download fresh data to check against a real "Open" price
test_data = yf.download(stock, period="5d")
test_data.columns = test_data.columns.get_level_values(0)

test_data.index = pd.to_datetime(test_data.index)
test_data['Day'] = test_data.index.dayofweek
test_data['Month'] = test_data.index.month
# If you used 'Quarter' in features, add it too:
test_data['Quarter'] = test_data.index.quarter

# Get features from the day before yesterday to predict yesterday's/today's open
features_input = test_data.iloc[[-2]][features]
actual_open = test_data.iloc[-1]
# actual_close = test_data.iloc[-1]['Close']

final_prediction = model.predict(features_input)[0]

print("-" * 30)
print(f"Yesturday Open:  ${actual_open['Open']:.2f}")
print(f"Yesturday High:  ${actual_open["High"]:.2f}")
print(f"Yesturday Low:   ${actual_open["Low"]:.2f}")
print(f"Yesturday Close: ${actual_open["Close"]:.2f}")
print("-" * 30)


print("-" * 30)
print(f"Predicted Open:  ${final_prediction[0]:.2f}")
print(f"Predicted High:  ${final_prediction[1]:.2f}")
print(f"Predicted Low:   ${final_prediction[2]:.2f}")
print(f"Predicted Close: ${final_prediction[3]:.2f}")
print("-" * 30)
