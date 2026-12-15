import json

py_code = """import numpy as np

class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    class Node:
        def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
            self.feature = feature
            self.threshold = threshold
            self.left = left
            self.right = right
            self.value = value
            self.is_leaf = value is not None

    def _calculate_variance_reduction(self, y, y_left, y_right):
        var_total = np.var(y)
        var_left = np.var(y_left)
        var_right = np.var(y_right)
        n = len(y)
        n_l, n_r = len(y_left), len(y_right)
        return var_total - (n_l / n * var_left + n_r / n * var_right)

    def _best_split(self, X, y, features):
        best_reduction = -float('inf')
        best_split = None
        for feat in features:
            X_col = X[:, feat]
            thresholds = np.unique(X_col)
            for thr in thresholds:
                left_mask = X_col <= thr
                right_mask = ~left_mask
                if sum(left_mask) == 0 or sum(right_mask) == 0:
                    continue
                y_left, y_right = y[left_mask], y[right_mask]
                reduction = self._calculate_variance_reduction(y, y_left, y_right)
                if reduction > best_reduction:
                    best_reduction = reduction
                    best_split = {
                        'feature': feat, 'threshold': thr,
                        'left_y': y_left, 'right_y': y_right,
                        'left_indices': left_mask, 'right_indices': right_mask
                    }
        return best_split

    def _build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        if (depth >= self.max_depth or n_samples < self.min_samples_split or len(np.unique(y)) == 1):
            return self.Node(value=np.mean(y))
        
        split = self._best_split(X, y, np.arange(n_features))
        if split is None:
            return self.Node(value=np.mean(y))
        
        return self.Node(
            feature=split['feature'], threshold=split['threshold'],
            left=self._build_tree(X[split['left_indices']], split['left_y'], depth + 1),
            right=self._build_tree(X[split['right_indices']], split['right_y'], depth + 1)
        )

    def fit(self, X, y):
        self.tree = self._build_tree(np.array(X), np.array(y))

    def _predict_row(self, x, node):
        if node.is_leaf: return node.value
        if x[node.feature] <= node.threshold: return self._predict_row(x, node.left)
        return self._predict_row(x, node.right)

    def predict(self, X):
        return np.array([self._predict_row(x, self.tree) for x in np.array(X)])


class RandomForestRegressorScratch:
    def __init__(self, n_estimators=10, max_depth=5, min_samples_split=2, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        rng = np.random.RandomState(self.random_state)
        X, y = np.array(X), np.array(y)
        n_samples = X.shape[0]

        for _ in range(self.n_estimators):
            indices = rng.choice(n_samples, size=n_samples, replace=True)
            tree = DecisionTreeRegressorScratch(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X[indices], y[indices])
            self.trees.append(tree)

    def predict(self, X):
        return np.mean(np.array([tree.predict(X) for tree in self.trees]), axis=0)
"""

test_code = """# Generate some dummy data
np.random.seed(42)
X_train = np.random.rand(100, 2) * 10
# True function: y = 3*x1 + 1.5*x2 + noise
y_train = 3 * X_train[:, 0] + 1.5 * X_train[:, 1] + np.random.randn(100)

print('Training Random Forest from scratch...')
rf = RandomForestRegressorScratch(n_estimators=5, max_depth=4)
rf.fit(X_train, y_train)

# Test
X_test = np.array([[5.0, 5.0], [2.0, 8.0]])
predictions = rf.predict(X_test)

print('\\nPredictions for [5, 5] and [2, 8]:')
print('Predicted:', predictions)
print('Expected obj: [22.5, 18.0]')
"""

notebook = {
  'cells': [
    {
      'cell_type': 'markdown',
      'metadata': {},
      'source': [
        '# Random Forest Regression (From Scratch)\\n',
        '\\n',
        'Building a pure-NumPy implementation of the **Decision Tree Regressor** and **Random Forest Regressor**, just like XGBoost and Ridge!\\n'
      ]
    },
    {
      'cell_type': 'code',
      'execution_count': None,
      'metadata': {},
      'outputs': [],
      'source': [s + '\\n' for s in py_code.split('\\n')][:-1] + [py_code.split('\\n')[-1]]
    },
    {
      'cell_type': 'markdown',
      'metadata': {},
      'source': [
        '### 2. Testing the Model\\n',
        "Let's verify the mathematics behind the tree structure with a simple dummy dataset..."
      ]
    },
    {
      'cell_type': 'code',
      'execution_count': None,
      'metadata': {},
      'outputs': [],
      'source': [s + '\\n' for s in test_code.split('\\n')][:-1] + [test_code.split('\\n')[-1]]
    }
  ],
  'metadata': {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3'}
  },
  'nbformat': 4,
  'nbformat_minor': 4
}

with open(r'd:\Project\Product_price_prediction-main\notebooks\Random_Forest_Regression_From_Scratch.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)

print('Notebook created securely via Python script!')
