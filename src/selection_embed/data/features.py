"""Statistical feature extraction from time series.

Extracts a rich set of statistical features from time series data, including:
- Basic statistics (mean, std, min, max, etc.)
- Distribution shape (skewness, kurtosis)
- Trend and seasonality proxies
- Noise and complexity measures
- Stationarity estimates
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Core feature extraction
# ---------------------------------------------------------------------------

def extract_statistical_features(time_series: np.ndarray | list) -> dict[str, float]:
    """Extract 20+ statistical features from a 1D time series.

    Parameters
    ----------
    time_series : array-like
        1D time series values.

    Returns
    -------
    dict[str, float]
        Dictionary of feature name -> value.
    """
    ts = np.asarray(time_series, dtype=np.float64).flatten()
    ts = ts[np.isfinite(ts)]
    n = len(ts)

    if n == 0:
        return {k: 0.0 for k in STAT_FEATURE_KEYS}

    # Basic statistics
    mean_val = float(np.mean(ts))
    std_val = float(np.std(ts))
    min_val = float(np.min(ts))
    max_val = float(np.max(ts))
    median_val = float(np.median(ts))
    q25 = float(np.percentile(ts, 25))
    q75 = float(np.percentile(ts, 75))
    iqr = q75 - q25

    # Distribution shape
    if std_val > 1e-12:
        skewness = float(np.mean(((ts - mean_val) / std_val) ** 3))
        kurtosis = float(np.mean(((ts - mean_val) / std_val) ** 4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0

    # MAD (robust dispersion)
    mad = float(np.median(np.abs(ts - median_val)))

    # Coefficient of variation
    cv = float(std_val / abs(mean_val)) if abs(mean_val) > 1e-12 else 0.0

    # Trend (linear regression slope, normalized by std)
    if n > 1:
        x = np.arange(n, dtype=np.float64)
        slope = float(np.polyfit(x, ts, 1)[0])
        trend_slope_norm = slope / (std_val + 1e-12)
    else:
        slope = 0.0
        trend_slope_norm = 0.0

    # Noise proxy (std of first differences)
    if n > 1:
        diff = np.diff(ts)
        noise_proxy = float(np.std(diff))
        noise_ratio = float(np.std(diff) / (std_val + 1e-12))
    else:
        noise_proxy = 0.0
        noise_ratio = 0.0

    # Periodicity proxy (max autocorrelation lag 2..max_lag)
    periodicity_proxy = 0.0
    dominant_period = 0.0
    if n >= 8 and std_val > 1e-12:
        max_lag = min(n // 2, 128)
        centered = ts - mean_val
        denom = float(np.dot(centered, centered))
        if denom > 1e-12:
            autocorrs = []
            for lag in range(2, max_lag):
                ac = float(np.dot(centered[:-lag], centered[lag:]) / denom)
                autocorrs.append(ac)
            periodicity_proxy = max(autocorrs)
            dominant_period = float(np.argmax(autocorrs) + 2)

    # Complexity / sample entropy proxy (approximate using sign changes)
    if n > 2:
        sign_changes = float(np.sum(np.diff(np.sign(np.diff(ts))) != 0))
        complexity = sign_changes / max(1, n - 2)
    else:
        complexity = 0.0

    # Stationarity proxy (ratio of rolling mean variance to overall variance)
    # Approximate: split into 4 segments, compare segment means
    stationarity_proxy = 0.0
    if n >= 20:
        n_seg = 4
        seg_len = n // n_seg
        seg_means = [float(np.mean(ts[i * seg_len:(i + 1) * seg_len])) for i in range(n_seg)]
        seg_var = float(np.var(seg_means))
        stationarity_proxy = 1.0 - min(1.0, seg_var / (std_val ** 2 + 1e-12))

    # Anomaly proxy (fraction of points > 3.5 MAD)
    if mad > 1e-12:
        robust_z = np.abs(ts - median_val) / (1.4826 * mad)
        anomaly_ratio_proxy = float(np.mean(robust_z > 3.5))
    else:
        anomaly_ratio_proxy = 0.0

    features = {
        "length": float(n),
        "mean": mean_val,
        "std": std_val,
        "min": min_val,
        "max": max_val,
        "median": median_val,
        "iqr": iqr,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "mad": mad,
        "cv": cv,
        "trend_slope": slope,
        "trend_slope_norm": trend_slope_norm,
        "noise_proxy": noise_proxy,
        "noise_ratio": noise_ratio,
        "periodicity_proxy": periodicity_proxy,
        "dominant_period": dominant_period,
        "complexity": complexity,
        "stationarity_proxy": stationarity_proxy,
        "anomaly_ratio_proxy": anomaly_ratio_proxy,
    }

    return features


# ---------------------------------------------------------------------------
# Ordered feature keys (for building feature vectors)
# ---------------------------------------------------------------------------

STAT_FEATURE_KEYS = [
    "length",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "iqr",
    "skewness",
    "kurtosis",
    "mad",
    "cv",
    "trend_slope_norm",
    "noise_ratio",
    "periodicity_proxy",
    "dominant_period",
    "complexity",
    "stationarity_proxy",
    "anomaly_ratio_proxy",
]

# Normalization ranges (clip + min-max scale to [0, 1])
# (low, high) for each feature
STAT_FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "length": (0.0, 14.0),             # log1p(length)
    "mean": (-10.0, 10.0),
    "std": (1e-6, 100.0),
    "min": (-100.0, 100.0),
    "max": (-100.0, 100.0),
    "median": (-10.0, 10.0),
    "iqr": (1e-6, 50.0),
    "skewness": (-10.0, 10.0),
    "kurtosis": (-5.0, 50.0),
    "mad": (1e-6, 50.0),
    "cv": (0.0, 5.0),
    "trend_slope_norm": (-1.0, 1.0),
    "noise_ratio": (0.0, 2.0),
    "periodicity_proxy": (0.0, 1.0),
    "dominant_period": (0.0, 7.0),       # log2(dominant_period + 1)
    "complexity": (0.0, 1.0),
    "stationarity_proxy": (0.0, 1.0),
    "anomaly_ratio_proxy": (0.0, 0.5),
}


def features_to_tensor(features_list: list[dict[str, float]]) -> np.ndarray:
    """Convert a list of feature dicts to a normalized float32 array.

    Parameters
    ----------
    features_list : list[dict[str, float]]
        List of feature dictionaries.

    Returns
    -------
    np.ndarray
        Shape ``(batch, n_features)`` float32 array with values in [0, 1].
    """
    batch = len(features_list)
    out = np.zeros((batch, len(STAT_FEATURE_KEYS)), dtype=np.float32)

    for col, key in enumerate(STAT_FEATURE_KEYS):
        low, high = STAT_FEATURE_RANGES[key]
        values = []
        for feat in features_list:
            val = feat.get(key, 0.0)
            if val is None:
                val = 0.0
            val = float(val)

            # Special transforms
            if key == "length":
                val = float(np.log1p(max(0.0, val)))
            elif key == "dominant_period":
                val = float(np.log2(max(1.0, val + 1)))

            values.append(val)

        arr = np.asarray(values, dtype=np.float32)
        arr = np.clip(arr, low, high)
        if high != low:
            arr = (arr - low) / (high - low)
        out[:, col] = arr

    return out


# ---------------------------------------------------------------------------
# Textual feature description (for text encoder input)
# ---------------------------------------------------------------------------

def format_text_description(
    meta_features: dict,
    *,
    include_dataset_name: bool = True,
    include_domain: bool = True,
) -> str:
    """Format dataset meta features into a concise text description.

    Used as input to the text encoder. Includes only information that
    a pure time-series model cannot easily learn.

    Parameters
    ----------
    meta_features : dict
        Meta features dictionary from the dataset.
    include_dataset_name : bool
        Whether to include the dataset name (domain label).
    include_domain : bool
        Whether to include domain-related fields.

    Returns
    -------
    str
        Formatted text description.
    """
    parts = []

    # Domain / source
    if include_dataset_name and meta_features.get("dataset_name"):
        parts.append(f"Dataset: {meta_features['dataset_name']}")

    # Basic structure
    length = meta_features.get("length", "?")
    dimension = meta_features.get("dimension", "?")
    parts.append(f"Length: {length}, Dimension: {dimension}")

    size = meta_features.get("size")
    if size:
        parts.append(f"Size: {size}")

    type_val = meta_features.get("type_value")
    if type_val:
        parts.append(f"Type: {type_val}")

    # Property labels (qualitative, conclusive judgments)
    properties = []
    if meta_features.get("trend"):
        properties.append("has trend")
    if meta_features.get("seasonal"):
        properties.append("seasonal")
    if meta_features.get("stationary"):
        properties.append("stationary")
    if meta_features.get("pattern"):
        properties.append("has pattern")
    if meta_features.get("shifting"):
        properties.append("concept shift")

    if meta_features.get("if_univariate"):
        properties.append("univariate")
    else:
        properties.append("multivariate")

    # Quantified properties
    periodicity = meta_features.get("periodicity_proxy")
    if periodicity is not None:
        strength = "strong" if periodicity > 0.8 else "moderate" if periodicity > 0.5 else "weak"
        properties.append(f"{strength} periodicity")

    noise = meta_features.get("noise_proxy")
    if noise is not None:
        noise_level = "high" if noise > 0.5 else "medium" if noise > 0.1 else "low"
        properties.append(f"{noise_level} noise")

    anomaly_rate = meta_features.get("anomaly_rate")
    if anomaly_rate is not None:
        parts.append(f"Anomaly rate: {anomaly_rate}")

    if properties:
        parts.append("Properties: " + ", ".join(properties))

    return "\n".join(parts)
