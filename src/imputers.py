from sklearn.impute import SimpleImputer

def build_numeric_imputer():
    return SimpleImputer(strategy="median")

def build_categorical_imputer():
    return SimpleImputer(strategy="most_frequent")
