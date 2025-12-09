import numpy as np

# -------------------------------
# Regression Metrics
# -------------------------------

def mean_squared_error(y_true, y_pred):
    """
    MSE = mean((y_true - y_pred)^2)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean((y_true - y_pred) ** 2)


def mean_absolute_error(y_true, y_pred):
    """
    MAE = mean(|y_true - y_pred|)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))


# -------------------------------
# Classification Metrics
# -------------------------------

def accuracy(y_true, y_pred):
    """
    Accuracy = correct / total
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(y_true == y_pred)


def precision_recall_f1(y_true, y_pred):
    """
    Returns: precision, recall, f1-score
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return precision, recall, f1
