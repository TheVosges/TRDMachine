import json
import matplotlib.pyplot as plt
from datetime import datetime
import os

def load_json_data(filepath="data.json"):
    """
    Loads JSON data from a specified file located in the same directory as the script.

    Args:
        filepath (str): The name of the JSON file to load.

    Returns:
        dict: A Python dictionary with the loaded data.
    """
    # Use os.path.join to create a path to the file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, filepath)

    try:
        with open(file_path, 'r') as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found in the same directory as the script.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from '{filepath}': {e}")
        return None

def decode_trades(data):
    """
    Decodes the given JSON data and prints trade information.

    Args:
        data (dict): A dictionary containing trade data.
    """
    if not data or "trades" not in data:
        print("Invalid data: 'trades' key not found.")
        return None, None
    
    try:
        # Get the ticker symbol from the keys of the 'trades' dictionary
        ticker_symbol = list(data["trades"].keys())[0]
        
        # Get the list of trades for the given ticker
        trades_list = data["trades"][ticker_symbol]

        print(f"--- Trade data for {ticker_symbol} ---")
        
        # Iterate through each trade and print the details
            
        return trades_list, ticker_symbol
        
    except KeyError as e:
        print(f"An error occurred while decoding the JSON data: Missing key {e}")
        return None, None

def plot_trades(trades_data, ticker):
    """
    Plots the price of each trade over time.

    Args:
        trades_data (list): A list of dictionaries containing trade data.
        ticker (str): The ticker symbol for the trades.
    """
    if not trades_data:
        return

    # Extract prices and timestamps
    prices = [trade['p'] for trade in trades_data]
    # Parse the timestamp string into a datetime object
    timestamps = [datetime.fromisoformat(trade['t'].replace('Z', '+00:00')) for trade in trades_data]

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(timestamps, prices, marker='o', linestyle='-')
    plt.title(f"Prices of {ticker} trades over time")
    plt.xlabel("Time")
    plt.ylabel("Price ($)")
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Load data from the file
    loaded_data = load_json_data()

    # If the data was loaded successfully, proceed with decoding and plotting
    if loaded_data:
        trades, symbol = decode_trades(loaded_data)

        # If the decoding was successful, plot the trades
        if trades:
            plot_trades(trades, symbol)
