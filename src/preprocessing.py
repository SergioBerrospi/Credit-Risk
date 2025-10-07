from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder


def preprocess_data(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pre processes data for modeling. Receives train, val and test dataframes
    and returns numpy ndarrays of cleaned up dataframes with feature engineering
    already performed.

    Arguments:
        train_df : pd.DataFrame
        val_df : pd.DataFrame
        test_df : pd.DataFrame

    Returns:
        train : np.ndarrary
        val : np.ndarrary
        test : np.ndarrary
    """
    # Print shape of input data
    print("Input train data shape: ", train_df.shape)
    print("Input val data shape: ", val_df.shape)
    print("Input test data shape: ", test_df.shape, "\n")

    # Make a copy of the dataframes
    working_train_df = train_df.copy()
    working_val_df = val_df.copy()
    working_test_df = test_df.copy()

    # columns (`DAYS_EMPLOYED` column).
    working_train_df["DAYS_EMPLOYED"] = working_train_df["DAYS_EMPLOYED"].replace({365243: np.nan})
    working_val_df["DAYS_EMPLOYED"] = working_val_df["DAYS_EMPLOYED"].replace({365243: np.nan})
    working_test_df["DAYS_EMPLOYED"] = working_test_df["DAYS_EMPLOYED"].replace({365243: np.nan})


    
    binary_categories=[]
    multiple_categories=[]


    for col in working_train_df.columns:
        if working_train_df[col].dtype == "object":
            if working_train_df[col].nunique() == 2:
                binary_categories.append(col)
            else:
                multiple_categories.append(col)


    ordinal_encoder = OrdinalEncoder()
    onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    if binary_categories:
        ordinal_encoder.fit(working_train_df[binary_categories])
    if multiple_categories:
        onehot_encoder.fit(working_train_df[multiple_categories])

    def encode_data(df):
        encoded_parts = []

        if binary_categories:
            ordinal_enc_array = ordinal_encoder.transform(df[binary_categories])
            ordinal_enc_df = pd.DataFrame(ordinal_enc_array, columns=binary_categories, index=df.index)
            encoded_parts.append(ordinal_enc_df)
        
        if multiple_categories:
            onehot_enc_array = onehot_encoder.transform(df[multiple_categories])
            onehot_enc_df = pd.DataFrame(onehot_enc_array, columns=onehot_encoder.get_feature_names_out(multiple_categories),index=df.index)
            encoded_parts.append(onehot_enc_df)

        numerical_columns = [col for col in df.columns if col not in binary_categories + multiple_categories]
        encoded_parts.append(df[numerical_columns])

        return pd.concat(encoded_parts, axis=1)

    train_encoded= encode_data(working_train_df)
    val_encoded = encode_data(working_val_df)
    test_encoded = encode_data(working_test_df)


    # working_train_df[binary_categories] = ordinal_encoder.transform(working_train_df[binary_categories])
    # working_val_df[binary_categories] = ordinal_encoder.transform(working_val_df[binary_categories])
    # working_test_df[binary_categories] = ordinal_encoder.transform(working_test_df[binary_categories])


    # working_train_df[multiple_categories] = onehot_encoder.transform(working_train_df[multiple_categories])
    # working_val_df[multiple_categories] = onehot_encoder.transform(working_val_df[multiple_categories])
    # working_test_df[multiple_categories] = onehot_encoder.transform(working_test_df[multiple_categories])
        
    


    
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train_encoded)

    train_imputed= imputer.transform(train_encoded)
    val_imputed = imputer.transform(val_encoded)
    test_imputed = imputer.transform(test_encoded)

    # Feature scaling with Min-Max scaler. Apply this to all the columns.}
    scaler = MinMaxScaler()
    scaler.fit(train_imputed)
    final_train_df = scaler.transform(train_imputed)
    final_val_df = scaler.transform(val_imputed)
    final_test_df = scaler.transform(test_imputed)

    return final_train_df, final_val_df, final_test_df