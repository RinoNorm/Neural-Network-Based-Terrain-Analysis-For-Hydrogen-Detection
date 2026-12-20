# Using Neural Networks to Search for Signs of Natural Hydrogen

Which sites should be surveyed first? This project approaches the question in two ways. One neural network evaluates soil, vegetation, terrain, and climate at a given location. The other scans satellite images for circular features that resemble labeled examples.

In some regions, researchers have observed elevated hydrogen concentrations in circular depressions. Similar shapes also occur in karst terrain, agricultural fields, and areas with sparse vegetation. The models therefore produce **a list of candidates for further investigation**. This list alone cannot establish whether a deposit exists, how concentrated the gas is, or how large the reserves are.

| Task | Input | Output |
|---|---|---|
| Evaluate sites using environmental features | `dataset.csv` with coordinates, labels, and 15 features | Predictions for test points in CSV format and GeoJSON layers for GIS |
| Select images containing circular structures | The `test/` folder and the trained `H2_circles_model.keras` model | A list of image numbers that meet the selection threshold |
| Extract features for your own points | A table of WGS 84 coordinates and access to Earth Engine | A table of soil, satellite, elevation, and climate variables |

The fully connected network and mapping form the core of the study. The convolutional network extends the project to satellite imagery. The models run independently. Coordinates are not transferred automatically between them.

[Getting started](#getting-started) · [Tabular network](#tabular-network) · [Convolutional network](#convolutional-network) · [Results](#results) · [Feature extraction](#feature-extraction) · [References](#references)

## Getting started

### 1. Prepare the files

Run all commands from the project root. If you only need one model, you can skip downloading the files for the other.

```text
.
├── H2_circles.py             # Train the tabular network and export points
├── H2_circles_cnn.py         # Select images and fine-tune the CNN
├── feachers_creator.py       # Extract features from Earth Engine
├── dataset.csv               # Input table for the fully connected network
├── H2_circles_model.keras    # Saved CNN, approximately 326 MiB
├── dataset/                  # Labeled images for training and validation
│   ├── 1/                    # Target visual class
│   └── 2/                    # All other images
└── test/
    └── test1/                # Unlabeled demonstration images
```

If you only have the scripts, prepare the data and model file separately. The `dataset/` folder and the `dataset.csv` table belong to different experiments.

### 2. Set up the environment

The project was tested with Python 3.12, TensorFlow 2.18.0, Keras 3.16.0, and NumPy 2.0.2. A CPU is sufficient to run the trained CNN and train the tabular model.

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Install the libraries** in the active environment

```bash
python -m pip install "tensorflow==2.18.0" "keras==3.16.0" "numpy==2.0.2" pandas
python -m pip install scikit-learn geopandas pyogrio
```

The second command is only required for the tabular network. In VS Code, use `Python: Select Interpreter` to select the interpreter from `.venv`. If the terminal cannot find `pip`, check the selected Python installation with `python -m pip --version`.

### 3. Select images with the trained CNN

1. Place the model in the project root and the images in `test/test1/`.
2. In `H2_circles_cnn.py`, replace the absolute paths in **all** calls that read or save files. Use `"test"` for the test images in `image_dataset_from_directory`, `"dataset"` in `model_fit`, and `"H2_circles_model.keras"` in both `load_model` calls and the `save` call. These relative paths are sufficient when running from the project root.
3. Leave `train_true = False` and run the following command.

```bash
python H2_circles_cnn.py
```

For the original 13 demonstration images, the saved model returned the following list.

```text
[5, 8, 9, 10, 13]
```

These are file positions starting at 1. Only the areas shown in images 7, 8, and 9 are thought to contain hydrogen deposits. The score refers to the visual class of the image. It does not indicate the probability that hydrogen is present.

### 4. Train the tabular network and export the map

Prepare `dataset.csv` using the header in the [Feature extraction](#feature-extraction) section. If you already have the completed table, you do not need access to Earth Engine.

The original `dataset.csv` is available only by contacting the author directly.

> [!WARNING]
> Each run trains the model from scratch and overwrites four output files in the current folder. Save previous results separately if you want to compare experiments.

```bash
python H2_circles.py
```

| Output file | Contents |
|---|---|
| `Model_results.csv` | Predicted class in the `Type` column |
| `True_classes.csv` | Ground truth class for the same points in the same order |
| `Model_results.geojson` | WGS 84 points with a `prediction` field |
| `True_classes.geojson` | The same points with a `test_y` field |

To display the points on geojson.io, import the GeoJSON file and select `prediction` under `Labels`.

The script saves predictions but does not save the tabular model or its preprocessing parameters. To apply the model to new unlabeled points, you will need to save the network, feature order, missing-value imputation rules, and scaling parameters separately.

## Tabular network

### What the classes mean

The table is based on 540 features from Supplementary Table S1 of the [study of circular depressions](https://doi.org/10.1029/2025EA004227). This study uses the following grouping.

| `Type` | Number of points | Meaning |
|---|---:|---|
| 1 | 60 | H₂ group. Includes sites with elevated hydrogen concentrations and similar structures nearby |
| 0 | 480 | Other features, including karst formations, circular agricultural fields, and areas classified as *Fairy circle* |

Membership in the H₂ group does not mean that gas measurements were taken at every point. The model learns to reproduce these labels.

### Data preprocessing

The `H2_circles.py` script separates the target variable `Type` and excludes the row number `№` and coordinates `X`, `Y` from the inputs. After classification, the coordinates are used to map the predictions.

1. The first random split assigns 324 points to training and sets aside 216 for evaluation. The second split divides those 216 points into 130 validation points and 86 test points. Both splits use `random_state=42` with stratification disabled.
2. The script subtracts the training set means and divides each feature by its standard deviation. For features with zero variance, the divisor is set to one.
3. For each numerical column with missing values, linear regression estimates those values from the other features. The current implementation runs 3,000 regression steps. The k-nearest neighbors branch handles categorical columns.
4. After imputation, the script standardizes the features again using the training set.

### Fully connected network architecture

Each row becomes a vector of 15 numbers.

| Layer | Output | Parameters | Purpose |
|---|---:|---:|---|
| `Input` | 15 | 0 | Geospatial features for one point |
| `Dense` + ReLU | 64 | 1,024 | Initial feature combinations, L2 = 10⁻⁵ |
| `Dense` + ReLU | 32 | 2,080 | Combinations of previous activations, L2 = 10⁻⁶ |
| `Dense` + ReLU | 16 | 528 | Compact representation of the point, L2 = 10⁻⁷ |
| `Dropout(0.5)` | 16 | 0 | Randomly sets half of the activations to zero on average during training |
| `LayerNormalization` | 16 | 32 | Normalizes activations within each sample |
| `Dense` + Softmax | 2 | 34 | Scores for classes 0 and 1 that sum to one |

The network has **3,698 trainable parameters**. The L2 penalty limits weight growth. Training uses Adam, sparse categorical cross-entropy with integer labels, and batches of 16 samples. After 10 epochs, the script uses `argmax` to select the class with the higher score. With `patience=50`, early stopping cannot trigger within 10 epochs, but `restore_best_weights=True` allows the model to restore the weights from the epoch with the lowest `val_loss`.

## Convolutional network

The model in `H2_circles_cnn.py` examines each image at three scales. The finer feature map preserves small edges, while each element of the coarser map covers a larger area of terrain. The network combines these representations and assigns **one class to the entire image**.

### Feature extraction

The loader resizes images to 416 × 416 pixels. The `Rescaling(1/255)` layer scales RGB values to the range from 0 to 1. Five convolutions follow, each with a 3 × 3 kernel, a stride of 2, `same` padding, ReLU activation, and `he_normal` initialization. Each step halves the width and height.

| Stage | Height × width × channels | Role |
|---|---|---|
| Input | 416 × 416 × 3 | Pixel intensity normalization |
| `p1` | 208 × 208 × 64 | First convolution |
| `p2` | 104 × 104 × 128 | Second convolution |
| `p3` | 52 × 52 × 256 | Highest-resolution branch |
| `p4` | 26 × 26 × 512 | Medium-resolution branch |
| `p5` | 13 × 13 × 1,024 | Deep, low-resolution branch |

After `p3` and `p5`, the `SpatialDropout2D(0.2)` layer randomly drops entire feature channels during training.

### Combining three scales

1. **Deep branch.** Five 3 × 3 convolutions with 512 filters each produce `x6` with dimensions of 13 × 13 × 512. A 1 × 1 convolution reduces the channel count to five. Two successive 2× upsampling steps using bilinear interpolation produce a 52 × 52 × 5 feature map.
2. **Medium-resolution branch.** The network upsamples `x6` to 26 × 26 and concatenates it with `p4` along the channel axis, producing 1,024 channels. Five 3 × 3 convolutions reduce the channel count to 256. A 1 × 1 convolution followed by 2× upsampling produces a second 52 × 52 × 5 feature map.
3. **Fine-detail branch.** A 1 × 1 convolution reduces the 256 channels of the medium-resolution branch to 128. Upsampling and concatenation with `p3` produce a 52 × 52 × 384 tensor. Five convolutions with 256 filters each and a 1 × 1 projection produce the third 52 × 52 × 5 feature map.

The `Concatenate` layer combines the three maps into a 52 × 52 × 15 tensor. The final 1 × 1 convolution reduces the channel count to two, `Flatten` converts the result into 5,408 numbers, and `Dense(2)` outputs two scores before normalization. The saved model contains **25 convolutional layers and 28,442,993 parameters**.

The architecture uses multi-scale feature fusion similar to the approach used in YOLO. Although the code specifies `num_outputs = 2 + 1 + num_classes`, the network trains exclusively on image-level labels. The five channels in each branch have no predefined interpretation as object coordinates or dimensions. The model does not output bounding boxes, circle centers, or geographic coordinates. The architecture aims to achieve accurate classification through deep learning.

### Why pred[0] is used

Keras sorts folder names and assigns zero-based indices. For `dataset/1` and `dataset/2`, the class order is `["1", "2"]`. After Softmax, the score for the first folder is therefore stored in `pred[0]`. The script labels an image as 1 if this score is at least 0.8. In the tabular experiment, 1 has a different meaning.

### Fine-tuning the CNN

> [!WARNING]
> With `train_true = True`, the script will overwrite `H2_circles_model.keras`. Make a backup or specify a new filename in `model.save(...)`.
> The script is optimized for `MacOS`. To run the model on `Windows`, you need to install `Ubuntu` and run the environment inside it. The script is not guaranteed to run without errors on `Windows`.

Fine-tuning requires folders for both classes, a trained model, and the `test/` directory, which the script reads before checking the flag. The script creates a new network, copies only the `Conv2D` layer weights from the saved model, and reinitializes the final `Dense` layer. All convolutional layers remain trainable. This branch does not support training from scratch without the original weights file.

Training runs for 10 epochs in batches of 16 images using Adam with a learning rate of 0.0001 and `SparseCategoricalCrossentropy(from_logits=True)`. The code explicitly specifies `tf.device("/GPU:0")`. To force execution on the CPU, replace it with `tf.device("/CPU:0")`. After training, reset `train_true = False` for regular image selection.

## Results

| Metric | Tabular network | Convolutional network |
|---|---:|---:|
| Original dataset | 540 points | 786 images |
| Evaluation | 86 test points | 157 validation images |
| True positives | 5 | 35 |
| True negatives | 77 | 91 |
| False positives | 2 | 6 |
| False negatives | 2 | 25 |
| Accuracy | 82 / 86 = 95.35% | 126 / 157 = 80.25% |
| Precision | 5 / 7 = 71.43% | 35 / 41 = 85.37% |
| Recall | 5 / 7 = 71.43% | 35 / 60 = 58.33% |

## Feature extraction

Skip this step if you already have a completed `dataset.csv` file. The `feachers_creator.py` script uses Google Earth Engine to extract values at the specified coordinates. The filename matches the spelling used in the project.

| Source | Fields | Spatial and temporal coverage |
|---|---|---|
| SoilGrids | `pH`, `sand`, `clay`, `silt`, `SOC`, `nitrogen`, `bulk_density` | Top 5 cm of soil, 250 m grid |
| Sentinel-2 | `NDVI`, `SAVI`, `BSI` | Median vegetation and bare soil indices for 2020–2024, 20 m grid |
| Copernicus DEM GLO-30 | `elevation`, `slope` | Elevation and slope, 30 m grid |
| TerraClimate | `precipitation`, `temperature`, `potential_evapotranspiration` | Mean annual precipitation and potential evapotranspiration totals, mean temperature for 1991–2020, approximately 4.6 km |

Prepare `TableS1_WGS84.csv` with the fields `X`, `Y`, and `Type`. Also retain a unique record number in `№` for subsequent training. You will need your own project with access to Earth Engine. Replace `YOUR_PROJECT_ID` with your project ID.

```bash
python -m pip install earthengine-api
python feachers_creator.py --authenticate --project YOUR_PROJECT_ID --input TableS1_WGS84.csv --output features_raw.csv
```

**Check the labels before training.** The feature extraction script adds `target` based on the condition `Type == "Fairy circle"`. In the course project, these features belong to class 0. To reproduce the study, set `Type` to the numeric label 1 only for the H₂ group and 0 for all other groups. Check the labels against the original Table S1. Remove `target` and any other auxiliary fields to avoid feeding extra features into the network. Save the result as `dataset.csv` with the following header.

```csv
№,Type,X,Y,pH,sand,clay,silt,SOC,nitrogen,bulk_density,NDVI,SAVI,BSI,elevation,slope,precipitation,temperature,potential_evapotranspiration
```

## Limitations and further evaluation

Nearby points may have almost identical soil and climate characteristics. In the original split, 37 of the 86 test points lie within one kilometer of a training point. Simply assigning each test point the class of its nearest training point based on coordinates yielded 86 correct predictions out of 86. This shows how strongly the classes cluster geographically. The network’s ability to perform in a new region remains an open question.

For the next experiment, it would be useful to hold out an entire region before training, split images by acquisition area, and fit imputation parameters using only the training data. The current script imputes missing values separately for the training set and for the combined set of points that will later form the validation and test sets.

Evaluating both models together will require georeferenced imagery. Predictions can be compared with geological maps and field gas measurements at the same locations.

## CNN Dataset and Pretrained Model

The CNN dataset and the pretrained model are available in the Releases section of this repository.
