import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.model_selection import train_test_split
from keras import Sequential, Input
from keras.layers import Dense, Dropout, LayerNormalization
from keras.regularizers import L2
from keras.callbacks import EarlyStopping

def knn(x_train, y_train, x, k):
    features = np.array(x_train)
    targets = np.array(y_train)
    distance = np.linalg.norm(features - x, axis=1)
    numbers = pd.DataFrame({"points": distance, "class": targets})
    numbers = numbers.sort_values("points")
    numbers = numbers[:k]
    return numbers["class"].value_counts().idxmax()

def linear_regression(x_train, y_train, alpha, iterations):
    y_train = np.array(y_train)
    w = np.zeros(x_train.shape[1])
    b = 0

    for _ in range(iterations):
        y = x_train @ w + b
        gradient_w = (2 / len(y_train)) * (x_train.T @ (y - y_train))
        gradient_b = (2 / len(y_train)) * np.sum(y - y_train)
        w = w - gradient_w * alpha
        b = b - gradient_b * alpha

    return w, b

def preprocessing(data, column=None, columns=None, normalization=True, split_data=None, mean_all=None, std_all=None, category_maps=None):
    # import
    if mean_all is None:
        params = []

    if str(type(data)) == "<class 'str'>":
        data = pd.read_csv(data)
    else:
        if data.shape[1] == 1:
            data = pd.DataFrame([data])
        else:
            data = pd.DataFrame(data)

    data = data.reset_index(drop=True)

    if column is not None:
        if str(type(column)) == "<class 'str'>":
            temporary_data = data.drop(columns=[column])
            y = data[column]
        else:
            temporary_data = data
            y = column
    else:
        temporary_data = data

    # cleaning
    if columns is not None:
        temporary_data = temporary_data.drop(columns=columns)

    # classifier
    numerical = temporary_data.select_dtypes(include="number").copy()
    categorical = temporary_data.select_dtypes(include=["object", "string", "category"]).astype("string").copy()

    if category_maps is None:
        category_maps = {name: {value: code for code, value in enumerate(sorted(categorical[name].dropna().unique()))} for name in categorical.columns}

    for name in categorical.columns:
        categorical[name] = categorical[name].map(category_maps[name]).astype(float)

    temporary_data = pd.concat([numerical, categorical], axis=1)

    # split
    if column is not None:
        y = y.loc[temporary_data.index]

    if split_data == True:
        train, val, train_y, val_y = train_test_split(temporary_data, y, test_size=0.4, random_state=42, shuffle=True, stratify=None)

    # normalization
    numeric_cols = numerical.columns.tolist()

    if normalization:
        reference = train if split_data else temporary_data

        if mean_all is None:
            mean_all = reference[numeric_cols].mean()
            std_all = reference[numeric_cols].std(ddof=0).replace(0, 1)

        frames = [train, val] if split_data else [temporary_data]

        for frame in frames:
            frame[numeric_cols] = (frame[numeric_cols] - mean_all) / std_all

    # imputer
    if split_data == True:
        c = 2
        n = -1
    else:
        c = 1

    for _ in range(c):
        if split_data == True:
            n += 1
            if n == 0:
                temporary_data = train
            else:
                temporary_data = val

        mask = temporary_data.isna()
        rows, cols = np.where(mask)
        coords = list(zip(rows, cols))
        col = []
        rows = []

        for r, c in coords:
            rows.append(r)
            col.append(temporary_data.columns[c])

        for column_name in temporary_data.columns:
            known = temporary_data[column_name].notna()
            missing = temporary_data[column_name].isna()

            if not missing.any():
                continue

            x = temporary_data.drop(columns=[column_name])
            averages = x.loc[known].mean().fillna(0)
            x = x.fillna(averages)

            mean = x.loc[known].mean()
            std = x.loc[known].std(ddof=0).replace(0, 1)
            x = (x - mean) / std

            y_train = temporary_data.loc[known, column_name].to_numpy(dtype=float)
            x_train = x.loc[known].to_numpy(dtype=float)
            x_missing = x.loc[missing].to_numpy(dtype=float)

            if column_name in categorical.columns:
                predictions = [knn(x_train, y_train, row, k=5) for row in x_missing]
            else:
                w, b = linear_regression(x_train, y_train, alpha=0.1 / (x_train.shape[1] + 1), iterations=3000)
                predictions = x_missing @ w + b

            temporary_data.loc[missing, column_name] = predictions

        if split_data == True:
            if n == 0:
                train = temporary_data
            else:
                val = temporary_data

    if split_data == True:
        return train, val, train_y, val_y, mean_all, std_all, category_maps
    else:
        if column is not None:
            return temporary_data, y
        else:
            return temporary_data

train, val, train_y, val_y, mean_all, std_all, category_maps = preprocessing("dataset.csv", "Type", columns=["№", "X", "Y"], normalization=True, split_data=True)
test, val, test_y, val_y = train_test_split(val, val_y, test_size=0.6, random_state=42, shuffle=True, stratify=None)

network_mean = train.mean()
network_std = train.std(ddof=0).replace(0, 1)
train = (train - network_mean) / network_std
val = (val - network_mean) / network_std
test = (test - network_mean) / network_std

# model
model = Sequential()
model.add(Input(shape=(train.shape[1],)))
model.add(Dense(64, activation="relu", kernel_regularizer=L2(0.00001)))
model.add(Dense(32, activation="relu", kernel_regularizer=L2(0.000001)))
model.add(Dense(16, activation="relu", kernel_regularizer=L2(0.0000001)))
model.add(Dropout(0.5))
model.add(LayerNormalization())
model.add(Dense(2, activation="softmax"))

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, train_y, batch_size=16, epochs=10, validation_data=(val, val_y), callbacks=[EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True)])
model.evaluate(val, val_y)

probabilities = model.predict(test)
predictions = probabilities.argmax(axis=-1)
pd.DataFrame({"Type": np.asarray(predictions)}).to_csv("Model_results.csv", index=False)
pd.DataFrame({"Type": np.asarray(test_y)}).to_csv("True_classes.csv", index=False)

# preparing data for geojson.io
source = pd.read_csv("dataset.csv")
result = source.loc[test.index, ["X", "Y"]].copy()
result["prediction"] = np.asarray(predictions)
result["test_y"] = test_y.loc[test.index].to_numpy()

gdf = gpd.GeoDataFrame(result, geometry=gpd.points_from_xy(result["X"], result["Y"]), crs="EPSG:4326")
gdf[["prediction", "geometry"]].to_file("Model_results.geojson", driver="GeoJSON", index=False)
gdf[["test_y", "geometry"]].to_file("True_classes.geojson", driver="GeoJSON", index=False)