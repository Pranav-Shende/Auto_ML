import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Separate feature columns into numeric and categorical lists."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number, "datetime64[ns]"]).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer with imputation, optional scaling, and safe one-hot encoding."""
    numeric_features, categorical_features = split_feature_types(X)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


# In progress....
# import pandas as pd
# import numpy as np
# from sklearn.compose import ColumnTransformer
# from sklearn.impute import SimpleImputer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import OneHotEncoder, StandardScaler


# def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
#     """Separate numeric, low-cardinality categorical, and dropped high-cardinality text columns."""
#     numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
#     obj_cols = X.select_dtypes(exclude=[np.number, "datetime64[ns]"]).columns.tolist()

#     categorical_features = []
#     high_card_cols = []
#     for col in obj_cols:
#         if X[col].nunique(dropna=True) <= 50:
#             categorical_features.append(col)
#         else:
#             high_card_cols.append(col)

#     return numeric_features, categorical_features, high_card_cols


# def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
#     numeric_features, categorical_features, _ = split_feature_types(X)

#     numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
#     if scale_numeric:
#         numeric_steps.append(("scaler", StandardScaler()))
#     numeric_pipeline = Pipeline(steps=numeric_steps)

#     categorical_pipeline = Pipeline(steps=[
#         ("imputer", SimpleImputer(strategy="most_frequent")),
#         ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
#     ])

#     transformers = []
#     if numeric_features:
#         transformers.append(("num", numeric_pipeline, numeric_features))
#     if categorical_features:
#         transformers.append(("cat", categorical_pipeline, categorical_features))

#     return ColumnTransformer(transformers=transformers, remainder="drop")