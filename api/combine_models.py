import pandas as pd

def combine_csv_files(file1_path, file2_path, output_path):
    """
    Combines half of the first CSV file with the full second CSV file.

    Args:
        file1_path (str): Path to the first CSV file.
        file2_path (str): Path to the second CSV file.
        output_path (str): Path to the output combined CSV file.
    """
    try:
        df1 = pd.read_csv(file1_path)
        df2 = pd.read_csv(file2_path)

        # Get half of the first DataFrame
#        half_df1 = df1.iloc[:len(df1) // 2]

        # Concatenate the DataFrames
        combined_df = pd.concat([df1.iloc[:10000], df2.iloc[:1000]], ignore_index=True)

        # Save the combined DataFrame to a new CSV file
        combined_df.to_csv(output_path, index=False)
        print(f"Combined CSV file saved to: {output_path}")

    except FileNotFoundError:
        print("Error: One or both input CSV files not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

# Example usage:
file1_path = "non_fraud_night_1.csv"  # Replace with the path to your first CSV file
file2_path = "fraud_night_1.csv"  # Replace with the path to your second CSV file`h`
output_path = "one_ten.csv"  # Replace with the desired output path

combine_csv_files(file1_path, file2_path, output_path)