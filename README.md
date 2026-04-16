# SANet Open-Source Package

SANet is an additive neural architecture for interpretable tabular modeling.  
The model assigns one subnet to each input feature, learns a feature-specific nonlinear shape function, and combines all subnet outputs additively into the final prediction.

This repository release contains:

- the SANet core implementation
- one parameter file for each real-world dataset used in the study
- a data-availability statement

Raw datasets are not redistributed here.

## Model overview

Overall architecture:

![SANet structure](images/structure.png)

Node-level design:

![SANet node design](images/node.png)

## What SANet does

SANet sits between two common modeling goals:

- strong nonlinear function approximation
- transparent additive decomposition

Instead of feeding all features through one entangled deep network, SANet builds:

1. one subnet per feature
2. one scalar feature contribution per subnet
3. one weighted additive aggregation across all features

This makes the final model easier to inspect than a conventional dense neural network while still allowing flexible nonlinear effects.

## Core design

The core file is:

- `SANet/sanet.py`

The main model stack in that file is:

- `BSplineLayer`
- `SANetSubnet`
- `SANet`

### 1. BSplineLayer

`BSplineLayer` replaces ordinary pointwise activations with trainable B-spline transformations plus a small base activation component.  
This gives each connection a smooth and learnable nonlinear response.

### 2. SANetSubnet

`SANetSubnet` models the contribution of a single feature.  
A subnet receives one scalar input and outputs one scalar contribution.

### 3. SANet

`SANet` creates one subnet for each feature and aggregates them additively:

- subnet output for feature 1
- subnet output for feature 2
- ...
- weighted sum of all subnet outputs

For binary classification, SANet applies a sigmoid to the aggregated logit.

## Released parameter files

The release includes one dataset-specific parameter file under:

- `SANet/params/GermanCredit/best_params.json`
- `SANet/params/SouthGermanCredit/best_params.json`
- `SANet/params/give/best_params.json`
- `SANet/params/shandong/best_params.json`
- `SANet/params/fannie/best_params.json`
- `SANet/params/bankfear/best_params.json`

These files store the preserved best configurations from the current research workspace.

Important note:

- some released parameter files come from exploratory upper-bound probing
- they are provided for transparency and code reuse
- they should not automatically be treated as official paper settings unless the manuscript explicitly says so

## Repository layout

```text
open_source_release/
|-- SANet/
|   |-- sanet.py
|   |-- __init__.py
|   `-- params/
|       |-- GermanCredit/
|       |-- SouthGermanCredit/
|       |-- give/
|       |-- shandong/
|       |-- fannie/
|       `-- bankfear/
|-- images/
|   |-- structure.png
|   `-- node.png
|-- DATA_AVAILABILITY.md
|-- LICENSE
`-- README.md
```

## Installation

The model is implemented in PyTorch.

Recommended setup (WSL Ubuntu 22.04, Python 3.10):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you need CUDA acceleration, install the matching PyTorch wheel from the official PyTorch instructions and keep the remaining dependencies from `requirements.txt`.

## Quick start

### 1. Import SANet

```python
import torch
from SANet.sanet import SANet
```

### 2. Build a classification model

`hidden_units` must end with `1`, because each subnet must output one scalar contribution.

```python
model = SANet(
    num_features=10,
    hidden_units=[8, 4, 1],
    num_intervals=8,
    k=3,
    task="classification",
    grid_range=(-1.0, 1.0),
    device=torch.device("cpu"),
)
```

### 3. Train with the built-in `fit()` interface

```python
X_train = torch.randn(256, 10)
y_train = torch.randint(0, 2, (256, 1)).float()
X_val = torch.randn(64, 10)
y_val = torch.randint(0, 2, (64, 1)).float()

history = model.fit(
    X_train,
    y_train,
    X_val=X_val,
    y_val=y_val,
    lr=1e-3,
    num_epochs=200,
    cov_lambda=0.0,
    batch_size=128,
    patience=20,
    verbose=True,
)
```

### 4. Forward pass and prediction scores

```python
X_test = torch.randn(32, 10)

model.eval()
with torch.no_grad():
    y_prob, subnet_outputs = model(X_test)

print(y_prob.shape)         # (32, 1)
print(subnet_outputs.shape) # (32, 10)
```

### 5. Inspect feature importance

```python
importance = model.feature_importances()
print(importance)
```

### 6. Extract shape functions

```python
x_grid, shape_values = model.shape_functions(num_points=200)
```

`shape_values` is a list with one learned curve per feature subnet.

### 7. Export symbolic formulas

```python
formulas = model.symbolic_formulas(num_points=200, basis_intervals=8)
for i, expr in enumerate(formulas):
    print(f"Feature {i}: {expr}")
```

## Loading a released parameter file

Example for `bankfear`:

```python
import json
from pathlib import Path

param_path = Path("SANet/params/bankfear/best_params.json")
params = json.loads(param_path.read_text(encoding="utf-8"))

model = SANet(
    num_features=32,  # replace with your actual feature dimension
    hidden_units=[params["hidden_units_1"], params["hidden_units_2"], 1],
    num_intervals=params["num_intervals"],
    k=params["k"],
    task="classification",
    grid_range=(-params["grid_bound"], params["grid_bound"]),
)
```

Then pass the remaining training hyperparameters into `fit()`:

```python
model.fit(
    X_train,
    y_train,
    X_val=X_val,
    y_val=y_val,
    lr=params["lr"],
    num_epochs=params["num_epochs"],
    cov_lambda=params["cov_lambda"],
    batch_size=params["batch_size"],
    patience=params["patience"],
    weight_decay=params["weight_decay"],
    grad_clip_norm=params["grad_clip_norm"],
)
```

## Notes on input preprocessing

SANet itself expects a numeric tensor input:

- shape: `(batch_size, num_features)`
- dtype: floating point

Typical upstream preprocessing includes:

- categorical encoding
- missing-value handling
- feature scaling

Those steps are data-pipeline choices and are not embedded in `sanet.py`.

## Data

See:

- `DATA_AVAILABILITY.md`

Raw datasets are not included in this repository release.

## License

This release is distributed under the MIT license:

- `LICENSE`
