import pickle
import numpy as np

print("Trying to load male dataset with raw pickle...")
with open("vocadiab_males_dataset.pkl", "rb") as f:
    try:
        import pandas
        print("Pandas version:", pandas.__version__)
        males = pickle.load(f)
        print("Loaded successfully")
        print("Type:", type(males))
        print("Content:", str(males)[:1000])
    except Exception as e:
        print("Error:", e)
        print("Trying numpy load instead...")
        f.seek(0)
        try:
            import numpy as np
            males = np.load(f, allow_pickle=True)
            print("Numpy load result:", males)
        except Exception as e2:
            print("Numpy also failed:", e2)
