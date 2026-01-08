import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_for_rf(df):
    """
    Standard preprocessing: Label Encoding for Categoricals.
    Necessary because Sklearn RF cannot handle strings/categories directly.
    """
    df_rf = df.copy()
    le = LabelEncoder()
    
    cat_cols = ['Airline', 'Origin', 'Dest']
    for col in cat_cols:
        df_rf[col] = le.fit_transform(df_rf[col])
        
    return df_rf

def preprocess_for_lgbm(df):
    """
    LightGBM preprocessing: Cast to 'category' dtype.
    This is much more memory efficient.
    """
    df_lgbm = df.copy()
    
    cat_cols = ['Airline', 'Origin', 'Dest', 'DayOfWeek', 'Month']
    for col in cat_cols:
        df_lgbm[col] = df_lgbm[col].astype('category')
        
    return df_lgbm