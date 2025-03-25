import pandas as pd
import numpy as np
import os

def split_csv(input_file, n):
    df = pd.read_csv(input_file)
    
    # Shuffle the dataset (optional, if you want random splits)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split the dataset into `n` parts
    split_dfs = np.array_split(df, n)
    
    store_dir = "data_for_nodes"
    os.makedirs(store_dir, exist_ok=True)
    for i, split_df in enumerate(split_dfs):
        split_df.to_csv(os.path.join(store_dir, f'split_part_{i+1}.csv'), index=False)
    
    print(f"Dataset split into {n} parts successfully!")


split_csv("healthcare_dataset.csv", 5)