import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add the dashboard directory to python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.price_predictor import PricePredictor
from ml.similarity_engine import SimilarityEngine

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')

def show_graphs():
    print("Loading models and data for **ALL CATEGORIES**... This may take a moment.")
    
    similarity_engine = SimilarityEngine(MODELS_DIR)
    price_predictor = PricePredictor(MODELS_DIR)

    print("\nVisualizing data for ALL products...")
    
    # 1. Fetch data for ALL products
    df = similarity_engine.products
    if df is not None and not df.empty:
        price_dist = df['discounted_price_clean'].dropna().tolist()
        
        # Ratings vs Price
        valid_df = df.dropna(subset=['discounted_price_clean', 'product_rating']).copy()
        valid_df['num_rating'] = pd.to_numeric(valid_df['product_rating'], errors='coerce')
        valid_df = valid_df.dropna(subset=['num_rating'])
        
        prices = valid_df['discounted_price_clean'].tolist()
        ratings = valid_df['num_rating'].tolist()
    else:
        price_dist = []
        prices = []
        ratings = []
    
    # Get best model data across ALL categories
    best_model = 'XGBoost'
    pred_data = price_predictor.global_predictions_data.get(best_model, {'actual': [], 'predicted': []})

    # Create Matplotlib Figure
    fig = plt.figure(figsize=(15, 5))
    fig.canvas.manager.set_window_title("Global Product Price Prediction Analysis")

    # --- Plot 1: Price Distribution Graph ---
    ax1 = plt.subplot(1, 3, 1)
    if price_dist:
        # Clip top 1% outliers (e.g. extremely expensive laptops) for better visualization
        p99 = np.percentile(price_dist, 99)
        clipped_dist = [p for p in price_dist if p <= p99]
        ax1.hist(clipped_dist, bins=30, color='skyblue', edgecolor='black')
        ax1.set_title(f'Price Distribution (All Products)')
        ax1.set_xlabel('Price (₹)')
        ax1.set_ylabel('Number of Products')
    else:
        ax1.text(0.5, 0.5, 'No distribution data', ha='center', va='center')

    # --- Plot 2: Feature (Rating) vs Price Graph ---
    ax2 = plt.subplot(1, 3, 2)
    if prices and ratings:
        ax2.scatter(prices, ratings, color='orange', alpha=0.3, edgecolors='none', s=20)
        ax2.set_xscale('log') # Log scale because prices vary wildly across all categories
        ax2.set_title('Rating vs Price (All Products)')
        ax2.set_xlabel('Price (₹) [Log Scale]')
        ax2.set_ylabel('Rating')
    else:
        ax2.text(0.5, 0.5, 'No rating data', ha='center', va='center')

    # --- Plot 3: Predicted vs Actual Graph ---
    ax3 = plt.subplot(1, 3, 3)
    if pred_data['actual'] and pred_data['predicted']:
        actual = pred_data['actual']
        predicted = pred_data['predicted']
        ax3.scatter(actual, predicted, color='pink', alpha=0.5, edgecolors='purple', s=20)
        
        # Perfect fit line
        max_val = max(max(actual), max(predicted))
        ax3.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='Perfect Fit')
        
        ax3.set_title(f'Predicted vs Actual Price\n(All Categories - {best_model} Model)')
        ax3.set_xlabel('Actual Price (₹)')
        ax3.set_ylabel('Predicted Price (₹)')
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, 'No prediction data', ha='center', va='center')

    plt.tight_layout()
    print("\nGraphs generated for ALL products! Close the graph window to exit.")
    plt.show()

if __name__ == '__main__':
    show_graphs()
