import os
import pandas as pd
import random

def generate_dataset(samples=1000):
    data = []

    for _ in range(samples):
        shoppers = random.randint(5, 200)
        avg_speed = round(random.uniform(0.5, 1.5), 2)
        aisle_density = round(shoppers / random.randint(20, 80), 2)
        time_step = random.randint(100, 1000)

        if aisle_density < 1.0:
            congestion = 0
        elif aisle_density < 2.5:
            congestion = 1
        else:
            congestion = 2

        data.append([
            shoppers,
            avg_speed,
            aisle_density,
            time_step,
            congestion
        ])

    df = pd.DataFrame(data, columns=[
        "num_shoppers",
        "avg_speed",
        "aisle_density",
        "time_step",
        "congestion"
    ])

    # -----------------------------
    # SAFE PATH HANDLING
    # -----------------------------
    # Get the absolute path of this file
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    # Go up one level to shop directory
    SHOP_DIR = os.path.dirname(CURRENT_DIR)
    # Create data directory path
    DATA_DIR = os.path.join(SHOP_DIR, "data")
    os.makedirs(DATA_DIR, exist_ok=True)

    output_path = os.path.join(DATA_DIR, "congestion_data.csv")
    df.to_csv(output_path, index=False)

    print(f"Dataset generated successfully at: {output_path}")
    print(f"Dataset shape: {df.shape}")
    print(f"Congestion distribution:\n{df['congestion'].value_counts().sort_index()}")
    return output_path

if __name__ == "__main__":
    generate_dataset()