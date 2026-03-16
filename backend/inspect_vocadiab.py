import pickle
import pandas as pd
import numpy as np

print("Loading male dataset...")
with open("vocadiab_males_dataset.pkl", "rb") as f:
    males = pickle.load(f)

print("Loading female dataset...")
with open("vocadiab_females_dataset.pkl", "rb") as f:
    females = pickle.load(f)

print("\n=== MALES ===")
print("Type:", type(males))
if hasattr(males, 'columns'):
    print("Columns:", males.columns.tolist())
    print("Shape:", males.shape)
    print("Head:\n", males.head(3))
else:
    print("Content sample:", str(males)[:500])

print("\n=== FEMALES ===")
print("Type:", type(females))
if hasattr(females, 'columns'):
    print("Columns:", females.columns.tolist())
    print("Shape:", females.shape)
    print("Head:\n", females.head(3))
else:
    print("Content sample:", str(females)[:500])
