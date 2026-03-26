import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "metadata.tsv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

os.makedirs(PLOTS_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH, sep="\t")

# ---------- Clean ----------
df["gender"] = df["gender"].fillna("unknown")
df["age"] = df["age"].fillna("unknown")
df["accent"] = df["accent"].fillna("unknown")


# ---------- 1. Distribution Plots ----------
def plot_distribution(column):
    counts = df[column].value_counts()

    plt.figure()
    counts.plot(kind="bar")
    plt.title(f"{column.capitalize()} Distribution")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=45)

    path = os.path.join(PLOTS_DIR, f"{column}_distribution.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return path


plot_paths = []
for col in ["gender", "age", "accent"]:
    plot_paths.append(plot_distribution(col))


# ---------- 2. Missing Metadata ----------
missing = df.isnull().mean() * 100

missing_path = os.path.join(PLOTS_DIR, "missing_metadata.png")

plt.figure()
missing.plot(kind="bar")
plt.title("Missing Metadata (%)")
plt.ylabel("Percentage")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(missing_path)
plt.close()

plot_paths.append(missing_path)


# ---------- 3. Imbalance Ratio ----------
def imbalance_ratio(column):
    counts = df[column].value_counts()
    if len(counts) <= 1:
        return None
    return counts.max() / counts.min()


imbalance_results = {}
for col in ["gender", "age", "accent"]:
    imbalance_results[col] = imbalance_ratio(col)

print("\n=== Imbalance Ratios ===")
for k, v in imbalance_results.items():
    print(f"{k}: {v}")


# ---------- 4. Save PDF ----------
pdf_path = os.path.join(PLOTS_DIR, "audit_plots.pdf")

with PdfPages(pdf_path) as pdf:
    for path in plot_paths:
        img = plt.imread(path)
        plt.figure()
        plt.imshow(img)
        plt.axis("off")
        pdf.savefig()
        plt.close()

print(f"\nAudit PDF saved at: {pdf_path}")


# ---------- 5. Summary Print ----------
print("\n=== Missing Metadata (%) ===")
print(missing)

print("\n=== Dataset Size ===")
print(len(df))