import pandas as pd
import numpy as np
import os

def split_csv(input_file, n, output_dir):
    df = pd.read_csv(input_file)
    
    # Shuffle the dataset (optional, if you want random splits)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    split_dfs = np.array_split(df, n)
    
    os.makedirs(output_dir, exist_ok=True)
    for i, split_df in enumerate(split_dfs):
        split_df.to_csv(os.path.join(output_dir, f'split_part_{i+1}.csv'), index=False)
    
    print(f"Dataset split into {n} parts successfully!")

def get_split_files(input_file, n, output_dir="data_for_nodes"):
    os.makedirs(output_dir, exist_ok=True)
    # Check if all split files exist
    file_names = [os.path.join(output_dir, f'split_part_{i+1}.csv') for i in range(n)]
    
    # If any split file is missing, call split_csv to generate them
    if not all(os.path.exists(file) for file in file_names):
        print("Some split files are missing, splitting the dataset...")
        split_csv(input_file, n, output_dir)
    else:
        print("All split files already exist.")
    
    return file_names

