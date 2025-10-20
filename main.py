import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error


def read_and_clean_csv(filename):
    """
    Reads a stock data CSV file, cleans it, and returns a DataFrame.
    """
    try:
        df = pd.read_csv(filename, parse_dates=['Date'])
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return None
    df = df.dropna(subset=['Close/Last'])
    df_cleaned = df.copy()
    df_cleaned['Close/Last'] = df_cleaned['Close/Last'].replace({'\$': ''}, regex=True).astype(float)
    df_cleaned = df_cleaned.set_index('Date')
    # The renaming line has been removed.
    return df_cleaned[['Close/Last']]

def load_fama_french_factors(filename):
    """
    Loads and processes Fama-French factor data from a CSV file.
    """
    try:
        ff_factors = pd.read_csv(filename, header=0, skiprows=4, skipfooter=1, engine='python')
        ff_factors = ff_factors.rename(columns={ff_factors.columns[0]: 'Date'})
        ff_factors['Date'] = pd.to_datetime(ff_factors['Date'], format='%Y%m%d')
        ff_factors = ff_factors.set_index('Date')
        
        for col in ff_factors.columns:
            ff_factors[col] = pd.to_numeric(ff_factors[col], errors='coerce') / 100
            
        return ff_factors.dropna()
    except FileNotFoundError:
        print(f"Error: The Fama-French file '{filename}' was not found.")
        return None

if __name__ == "__main__":
    # --- 1. Load All Data ---
    # The ticker argument is no longer needed.
    stock_data = read_and_clean_csv("aapl6m.csv")
    ff_factors = load_fama_french_factors("F-F_Research_Data_5_Factors_2x3_daily.csv")

    if stock_data is not None and ff_factors is not None:
        # --- 2. Prepare Data ---
        merged_df = pd.merge(stock_data, ff_factors, left_index=True, right_index=True, how="inner")
        merged_df.sort_index(inplace=True)
        
        # Renamed columns for generic use instead of 'AAPL'.
        merged_df['stock_returns'] = merged_df['Close/Last'].pct_change()
        merged_df['stock_excess'] = merged_df['stock_returns'] - merged_df['RF']
        
        merged_df = merged_df.rename(columns={'Mkt-RF': 'Mkt_excess'})
        merged_df.dropna(inplace=True)
        

        # --- 3. Split Data into Training and Testing Sets ---
        split_date = merged_df.index.max() - pd.DateOffset(months=1)
        train_df = merged_df[merged_df.index <= split_date]
        test_df = merged_df[merged_df.index > split_date].copy()

        # --- 4. Train Models on the First 5 Months ---
        # Updated to use the new generic column name.
        Y_train = train_df['stock_excess']
        X_train_capm = sm.add_constant(train_df['Mkt_excess'])
        capm_model = sm.OLS(Y_train, X_train_capm).fit()
        X_train_ff3 = sm.add_constant(train_df[['Mkt_excess', 'SMB', 'HML']])
        ff3_model = sm.OLS(Y_train, X_train_ff3).fit()
        X_train_ff5 = sm.add_constant(train_df[['Mkt_excess', 'SMB', 'HML', 'RMW', 'CMA']])
        ff5_model = sm.OLS(Y_train, X_train_ff5).fit()

        # --- 5. Predict on the 6th Month (Out-of-Sample) ---
        X_test_capm = sm.add_constant(test_df['Mkt_excess'])
        test_df['CAPM_predicted_excess'] = capm_model.predict(X_test_capm)
        X_test_ff3 = sm.add_constant(test_df[['Mkt_excess', 'SMB', 'HML']])
        test_df['FF3_predicted_excess'] = ff3_model.predict(X_test_ff3)
        X_test_ff5 = sm.add_constant(test_df[['Mkt_excess', 'SMB', 'HML', 'RMW', 'CMA']])
        test_df['FF5_predicted_excess'] = ff5_model.predict(X_test_ff5)

        # --- 5.5 Evaluate Prediction Accuracy on Test Data ---
        # Updated to use the new generic column name.
        actual_returns = test_df['stock_excess']
        rmse_capm = np.sqrt(mean_squared_error(actual_returns, test_df['CAPM_predicted_excess']))
        rmse_ff3 = np.sqrt(mean_squared_error(actual_returns, test_df['FF3_predicted_excess']))
        rmse_ff5 = np.sqrt(mean_squared_error(actual_returns, test_df['FF5_predicted_excess']))

        print("--- Prediction Accuracy on Test Data (6th Month) ---")
        print(f"CAPM Root Mean Squared Error: {rmse_capm:.6f}")
        print(f"Fama-French 3-Factor Root Mean Squared Error: {rmse_ff3:.6f}")
        print(f"Fama-French 5-Factor Root Mean Squared Error: {rmse_ff5:.6f}\n")

        # --- 6. Calculate Predicted Prices for the 6th Month ---
        # Updated to use 'Close/Last' and a generic 'previous_close'.
        test_df['previous_close'] = test_df['Close/Last'].shift(1)
        test_df.iloc[0, test_df.columns.get_loc('previous_close')] = train_df['Close/Last'].iloc[-1]
        
        for model in ['CAPM', 'FF3', 'FF5']:
            predicted_return = test_df[f'{model}_predicted_excess'] + test_df['RF']
            test_df[f'{model}_predicted_price'] = test_df['previous_close'] * (1 + predicted_return)

        # --- 7. Visualize the Results ---
        plt.figure(figsize=(14, 7))
        # Updated to plot 'Close/Last' for the actual price line.
        plt.plot(merged_df.index, merged_df['Close/Last'], label='Actual Price', color='black', linewidth=2)
        plt.plot(test_df.index, test_df['CAPM_predicted_price'], label='CAPM (Prediction)', linestyle='--')
        plt.plot(test_df.index, test_df['FF3_predicted_price'], label='FF3 (Prediction)', linestyle='--')
        plt.plot(test_df.index, test_df['FF5_predicted_price'], label='FF5 (Prediction)', linestyle='--')
        plt.axvline(x=split_date, color='grey', linestyle='--', label='Training/Test Split')
        plt.title('CAPM model comparison')
        plt.xlabel('Date')
        plt.ylabel('Stock Price ($)')
        plt.legend()
        plt.grid(True)
        plt.show()
