import json

file_path = r'd:\Project\Product_price_prediction-main\notebooks\Random_Forest_Regression_From_Scratch.ipynb'

with open(file_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# we keep only the markdown cell and the main algorithm cell
nb['cells'] = nb['cells'][:2]

# Helpers
helper_markdown = {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["## 2. Helper Utilities"]
}
helper_code = {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import matplotlib.pyplot as plt\n",
    "import matplotlib.gridspec as gridspec\n",
    "\n",
    "np.set_printoptions(precision=4, suppress=True)\n",
    "plt.rcParams['figure.facecolor'] = '#0d0f1a'\n",
    "plt.rcParams['axes.facecolor']   = '#13162b'\n",
    "plt.rcParams['axes.edgecolor']   = '#252a4a'\n",
    "plt.rcParams['axes.labelcolor']  = '#e2e8f0'\n",
    "plt.rcParams['xtick.color']      = '#7c85b0'\n",
    "plt.rcParams['ytick.color']      = '#7c85b0'\n",
    "plt.rcParams['text.color']       = '#e2e8f0'\n",
    "plt.rcParams['grid.color']       = '#1a1e35'\n",
    "plt.rcParams['grid.alpha']       = 0.8\n",
    "plt.rcParams['font.family']      = 'DejaVu Sans'\n",
    "\n",
    "ORANGE  = '#f97316'\n",
    "AMBER   = '#fbbf24'\n",
    "PINK    = '#f472b6'\n",
    "\n",
    "def make_regression(n_samples=300, n_features=10, noise=25.0, random_state=42):\n",
    "    rng = np.random.RandomState(random_state)\n",
    "    X = rng.randn(n_samples, n_features)\n",
    "    true_weights = rng.randn(n_features) * 3\n",
    "    y = X @ true_weights + noise * rng.randn(n_samples)\n",
    "    return X, y\n",
    "\n",
    "def train_test_split(X, y, test_size=0.2, random_state=42):\n",
    "    rng = np.random.RandomState(random_state)\n",
    "    n = X.shape[0]\n",
    "    n_test = max(1, int(np.ceil(test_size * n)))\n",
    "    idx = rng.permutation(n)\n",
    "    test_idx, train_idx = idx[:n_test], idx[n_test:]\n",
    "    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]\n",
    "\n",
    "def mean_squared_error(y_true, y_pred):\n",
    "    return float(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))\n",
    "\n",
    "def mean_absolute_error(y_true, y_pred):\n",
    "    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))\n",
    "\n",
    "def r2_score(y_true, y_pred):\n",
    "    y_true = np.array(y_true, dtype=float)\n",
    "    y_pred = np.array(y_pred, dtype=float)\n",
    "    ss_res = np.sum((y_true - y_pred) ** 2)\n",
    "    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)\n",
    "    return float(1.0 - ss_res / ss_tot) if ss_tot != 0 else 0.0\n",
    "\n",
    "print('✅ Utilities defined')"
   ]
}

data_markdown = {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["## 3. Generate Dataset & Split"]
}
data_code = {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Generate synthetic regression dataset\n",
    "X, y = make_regression(n_samples=400, n_features=10, noise=20.0, random_state=42)\n",
    "\n",
    "# Train / test split\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "\n",
    "print(f'Dataset  : {X.shape[0]} samples × {X.shape[1]} features')\n",
    "print(f'Train set: {X_train.shape[0]} samples')\n",
    "print(f'Test  set: {X_test.shape[0]} samples')\n",
    "print(f'y range  : [{y.min():.2f}, {y.max():.2f}]')"
   ]
}

train_markdown = {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["## 4. Train the Model"]
}
train_code = {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "model = RandomForestRegressorScratch(\n",
    "    n_estimators     = 50,\n",
    "    max_depth        = 6,\n",
    "    min_samples_split= 2,\n",
    "    random_state     = 42\n",
    ")\n",
    "\n",
    "print('Training Random Forest Regressor...')\n",
    "model.fit(X_train, y_train)\n",
    "print(f'✅ Done! {len(model.trees)} trees built.')"
   ]
}

eval_markdown = {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["## 5. Evaluation Metrics"]
}
eval_code = {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "y_pred_train = model.predict(X_train)\n",
    "y_pred_test  = model.predict(X_test)\n",
    "\n",
    "train_r2  = r2_score(y_train, y_pred_train)\n",
    "test_r2   = r2_score(y_test,  y_pred_test)\n",
    "train_mse = mean_squared_error(y_train, y_pred_train)\n",
    "test_mse  = mean_squared_error(y_test,  y_pred_test)\n",
    "test_mae  = mean_absolute_error(y_test,  y_pred_test)\n",
    "\n",
    "print('=' * 45)\n",
    "print('  Random Forest Regressor — Metrics')\n",
    "print('=' * 45)\n",
    "print(f'  Train R²  : {train_r2:.4f}')\n",
    "print(f'  Test  R²  : {test_r2:.4f}')\n",
    "print(f'  Train MSE : {train_mse:.4f}')\n",
    "print(f'  Test  MSE : {test_mse:.4f}')\n",
    "print(f'  Test  MAE : {test_mae:.4f}')\n",
    "print('=' * 45)"
   ]
}

vis_markdown = {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["## 6. Visualisations\n\n### 6.1 Actual vs Predicted"]
}
vis_code = {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(7, 7))\n",
    "ax.scatter(y_test, y_pred_test, alpha=0.6, color=ORANGE, edgecolors='white',\n",
    "           linewidths=0.4, s=50, label='Predictions', zorder=3)\n",
    "\n",
    "mn = min(y_test.min(), y_pred_test.min())\n",
    "mx = max(y_test.max(), y_pred_test.max())\n",
    "ax.plot([mn, mx], [mn, mx], '--', color=PINK, lw=2, label='Perfect fit', zorder=2)\n",
    "\n",
    "ax.set_xlabel('Actual')\n",
    "ax.set_ylabel('Predicted')\n",
    "ax.set_title(f'Random Forest — Actual vs Predicted  (Test R² = {test_r2:.4f})', pad=14)\n",
    "ax.legend()\n",
    "ax.grid(True)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
}

nb['cells'].extend([
    helper_markdown, helper_code,
    data_markdown, data_code,
    train_markdown, train_code,
    eval_markdown, eval_code,
    vis_markdown, vis_code
])

with open(file_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print("Notebook thoroughly improved!")
