import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    # Remove currency symbol and commas from Price and convert to float
    df['Price'] = df['Price'].str.replace('₹', '', regex=False).str.replace(',', '', regex=False)
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

    # Convert Rating to numeric, coerce errors to NaN
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')

    return df

def explore_data(df):
    print("Dataframe Info:")
    print(df.info())
    print("\nDataframe Description:")
    print(df.describe(include='all'))

def ask_questions(df):
    print("\nNumber of laptops:", len(df))
    print("Number of missing prices:", df['Price'].isna().sum())
    print("Number of missing ratings:", df['Rating'].isna().sum())

    # Extract brand from Name (first word)
    df['Brand'] = df['Name'].apply(lambda x: x.split()[0])

    print("\nTop 5 brands by count:")
    print(df['Brand'].value_counts().head())

    print("\nAverage price by brand:")
    print(df.groupby('Brand')['Price'].mean().sort_values(ascending=False).head())

    print("\nAverage rating by brand:")
    print(df.groupby('Brand')['Rating'].mean().sort_values(ascending=False).head())

def visualize_data(df):
    sns.set(style="whitegrid")

    plt.figure(figsize=(10,6))
    sns.histplot(df['Price'].dropna(), bins=30, kde=True)
    plt.title('Price Distribution')
    plt.xlabel('Price (₹)')
    plt.ylabel('Count')
    plt.savefig('TASK_2/price_distribution.png')
    plt.close()

    plt.figure(figsize=(10,6))
    sns.histplot(df['Rating'].dropna(), bins=20, kde=True)
    plt.title('Rating Distribution')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.savefig('TASK_2/rating_distribution.png')
    plt.close()

    plt.figure(figsize=(12,8))
    top_brands = df['Brand'].value_counts().nlargest(10).index
    sns.boxplot(x='Brand', y='Price', data=df[df['Brand'].isin(top_brands)])
    plt.title('Price Distribution by Top 10 Brands')
    plt.xticks(rotation=45)
    plt.savefig('TASK_2/price_by_brand.png')
    plt.close()

    plt.figure(figsize=(12,8))
    sns.scatterplot(x='Price', y='Rating', data=df)
    plt.title('Price vs Rating')
    plt.xlabel('Price (₹)')
    plt.ylabel('Rating')
    plt.savefig('TASK_2/price_vs_rating.png')
    plt.close()

def detect_anomalies(df):
    # Detect outliers in Price using IQR
    Q1 = df['Price'].quantile(0.25)
    Q3 = df['Price'].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df['Price'] < (Q1 - 1.5 * IQR)) | (df['Price'] > (Q3 + 1.5 * IQR))]
    print(f"\nNumber of price outliers detected: {len(outliers)}")

    # Detect outliers in Rating (assuming rating scale 0-5)
    rating_outliers = df[(df['Rating'] < 0) | (df['Rating'] > 5)]
    print(f"Number of rating outliers detected: {len(rating_outliers)}")

def main():
    filepath = 'TASK_1/scraped_laptops.csv'
    df = load_data(filepath)
    df = clean_data(df)
    explore_data(df)
    ask_questions(df)
    visualize_data(df)
    detect_anomalies(df)
    print("\nEDA completed. Plots saved in TASK_2 folder.")

if __name__ == "__main__":
    main()
