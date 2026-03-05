import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA

# 1. Data Preprocessing
df = pd.read_csv('ADANIPORTS.csv')
df['Date'] = pd.to_datetime(df['Date']) #
df.set_index('Date', inplace=True)
df = df['Close'].fillna(method='ffill') #

# 2. Visualize Trend
plt.figure(figsize=(10,6))
plt.plot(df)
plt.title('ADANIPORTS Closing Price Trend')
plt.savefig('trend.png')

# 3. ADF Test for Stationarity
result = adfuller(df)
print(f'ADF Statistic: {result[0]}, p-value: {result[1]}')

# 4. ARIMA Implementation
# Note: Use d=1 if p-value > 0.05
model = ARIMA(df, order=(1, 1, 1)) 
model_fit = model.fit()

# 5. 30-Day Forecast
forecast = model_fit.forecast(steps=30)
plt.figure(figsize=(10,6))
plt.plot(df.tail(100), label='Historical')
plt.plot(forecast, label='Forecast', color='red')
plt.legend()
plt.savefig('forecast.png')
