import pandas as pd

df = pd.read_csv("data/metadata.csv")

print("\nColumns:\n", df.columns)

print("\nSample rows:\n", df.head())

print("\nValue counts:")
for col in ["gender", "age", "accent"]:
    print(f"\n{col}:\n", df[col].value_counts(dropna=False))

print("\nMissing values (%):")
print(df.isnull().mean() * 100)