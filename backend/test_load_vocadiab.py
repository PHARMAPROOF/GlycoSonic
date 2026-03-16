import sys
import pandas as pd
import types

# Create a mock module for pandas.core.indexes.numeric
mod = types.ModuleType('pandas.core.indexes.numeric')
mod.NumericIndex = pd.Index
mod.Int64Index = pd.Index
mod.Float64Index = pd.Index
sys.modules['pandas.core.indexes.numeric'] = mod

try:
    df_m = pd.read_pickle('vocadiab_males_dataset.pkl')
    print("Males shape:", df_m.shape)
    print("Males columns:", list(df_m.columns)[:10])
    print(df_m.head())
    
    df_f = pd.read_pickle('vocadiab_females_dataset.pkl')
    print("Females shape:", df_f.shape)
    print("Females columns:", list(df_f.columns)[:10])
except Exception as e:
    import traceback
    traceback.print_exc()

