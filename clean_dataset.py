import pandas as pd
# 1. Data Collection
# Medical dataset collected from Kaggle

# 2.data loading

df = pd.read_csv("train_data_chatbot.csv")
print("Original Rows:", len(df))

# 3. Data Cleaning
df = df[df["label"] == 1.0]
df = df.dropna()
print("Rows after cleaning:", len(df))

# Save cleaned dataset
df.to_csv("clean_medical_dataset.csv", index=False)
print("Dataset cleaned successfully!")


print("Rows and Columns:", df.shape)
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print(df.head())


# 4.Data Cleaning

print("Missing Values:")
print(df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()
print("\nDataset Shape After Cleaning:", df.shape)
