import pandas as pd
import numpy as np

path = "data/processed/mtc_uav/patch_manifest.csv"
df = pd.read_csv(path)

print("\n========== SPLIT DISTRIBUTION ==========")

for split in ["train", "val"]:
    data = df[df["split"] == split]
    counts = data["point_count"]

    print(f"\n{split.upper()}")
    print("Patches:", len(data))
    print("Mean:", counts.mean())
    print("Median:", counts.median())
    print("Std:", counts.std())
    print("Min:", counts.min())
    print("Max:", counts.max())
    print("Empty patches:", (counts == 0).sum())
    print("Non-empty patches:", (counts > 0).sum())

    print("\nCount frequencies:")
    print(counts.value_counts().sort_index().to_string())

    print("\nCount intervals:")
    bins = [-1, 0, 2, 5, 10, 20]
    labels = ["0", "1-2", "3-5", "6-10", "11-20"]

    print(pd.cut(
        counts,
        bins=bins,
        labels=labels
    ).value_counts(sort=False).to_string())

print("\n========== CONSTANT BASELINE ==========")

train_mean = df.loc[
    df["split"] == "train", "point_count"
].mean()

val_counts = df.loc[
    df["split"] == "val", "point_count"
].to_numpy()

predictions = np.full_like(
    val_counts,
    train_mean,
    dtype=float
)

errors = predictions - val_counts

print("Train mean prediction:", train_mean)
print("Validation MAE:", np.abs(errors).mean())
print("Validation RMSE:", np.sqrt(np.mean(errors ** 2)))

print("\nAnalysis completed.")
