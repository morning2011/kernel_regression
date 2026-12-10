"""The :mod:`sklearn.kernel_regressor` module implements the Kernel Regressor.
"""
# Author: Jan Hendrik Metzen <janmetzen@mailbox.de>
#
# License: BSD 3 clause

import inspect

import numpy as np

from sklearn.metrics.pairwise import pairwise_kernels, euclidean_distances
from sklearn.base import BaseEstimator, RegressorMixin


def _kernel_accepts_gamma(kernel):
    """Whether ``kernel`` can be called with a ``gamma`` keyword.

    Built-in gamma-less kernels (linear, cosine, additive_chi2) and
    two-argument custom callables reject the unconditional ``gamma`` forwarding
    used by the original implementation.  Signatures that cannot be
    introspected keep the historical call behavior.
    """
    try:
        parameters = inspect.signature(kernel).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return "gamma" in parameters


def _pairwise_kernel_matrix(X, Y, kernel, gamma):
    """Compute the kernel matrix while forwarding only supported parameters.

    Gamma-aware kernels receive ``gamma`` exactly as before (``None`` keeps
    the kernel's own default); gamma-less kernels and plain callables are
    invoked without it, matching the documented behavior that ``gamma`` is
    ignored by kernels which do not use it.
    """
    if isinstance(kernel, str):
        # filter_params drops keywords that the chosen kernel does not define.
        return pairwise_kernels(X, Y, metric=kernel,
                                 filter_params=True, gamma=gamma)
    if _kernel_accepts_gamma(kernel):
        return pairwise_kernels(X, Y, metric=kernel, gamma=gamma)
    return pairwise_kernels(X, Y, metric=kernel)


def _nadaraya_watson(K, y):
    """Nadaraya-Watson weighted average from a kernel matrix.

    ``K`` has shape ``(n_train, n_query)`` and contains the kernel weights
    of every training sample for every query; ``y`` holds the training
    targets of shape ``(n_train,)``.  The ratio is invariant to a common
    positive scale factor of each query's column, which allows the RBF path
    to use max-shifted (stabilized) weights.
    """
    y = np.asarray(y)
    if y.size and np.all(y == y[0]):
        # The Nadaraya-Watson estimate of a constant target is exactly that
        # constant for every query.  Return it directly so that the constant
        # is reproduced bit-for-bit and no (possibly zero) normalization can
        # turn the result into NaN.
        return np.full(K.shape[1], y[0],
                       dtype=np.result_type(K.dtype, y.dtype))
    return (K * y[:, None]).sum(axis=0) / K.sum(axis=0)


def _rbf_predict_one(X_train, y, query, gamma):
    """Stable Nadaraya-Watson prediction for a single RBF query.

    The raw RBF weights ``exp(-gamma * ||x - q||**2)`` underflow to zero for
    queries far from every training sample, making the normalized average
    ``0/0`` (NaN).  The log-weights are therefore shifted by their maximum
    before exponentiation: the largest stabilized weight is exactly 1 and
    all relative weights are preserved up to floating-point rounding.  The
    computation for one query is self-contained and uses the same operation
    sequence regardless of the batch the query belongs to.
    """
    if gamma is None:
        # Match the default of sklearn.metrics.pairwise.rbf_kernel.
        gamma = 1.0 / X_train.shape[1]

    diff = X_train - query
    with np.errstate(over="ignore", invalid="ignore"):
        sq_dist = np.sum(diff * diff, axis=1)
        log_weights = -np.asarray(gamma, dtype=np.float64) * sq_dist
        log_max = np.max(log_weights)
        weights = np.exp(log_weights - log_max)
        numerator = np.sum(y * weights)
        denominator = np.sum(weights)
    return numerator / denominator


def _rbf_log_weights(X_train, X_query, gamma):
    """Logarithm of the RBF kernel weights ``-gamma * ||x - q||**2``.

    The squared Euclidean distances use the same definition as
    :func:`sklearn.metrics.pairwise.rbf_kernel`.  Working in log-space lets
    the caller apply a per-query max-shift before exponentiation, so weights
    whose raw kernel values underflow to zero (queries far from every
    training sample) still contribute through their relative magnitudes.
    """
    if gamma is None:
        # Match the default of sklearn.metrics.pairwise.rbf_kernel.
        gamma = 1.0 / X_train.shape[1]
    sq_dist = euclidean_distances(X_train, X_query, squared=True)
    return -np.asarray(gamma, dtype=np.float64) * sq_dist


def _stable_rbf_predict(X_train, y, X_query, gamma):
    """Stable Nadaraya-Watson prediction for the RBF kernel.

    Queries are evaluated one at a time with the same deterministic
    computation, so a query's prediction is unchanged whether it is scored
    in one large batch, in a one-row batch, as part of split batches, or
    after the query order has been permuted.
    """
    X_train = np.asarray(X_train)
    y = np.asarray(y)
    X_query = np.asarray(X_query)
    n_query = X_query.shape[0]

    if y.size and np.all(y == y[0]):
        # The Nadaraya-Watson estimate of a constant target is exactly that
        # constant for every query; return it bit-for-bit instead of relying
        # on floating-point normalization (which could also fail when all
        # raw weights underflow).
        return np.full(n_query, y[0],
                      dtype=np.result_type(np.float64, y.dtype))

    predictions = np.empty(n_query,
                           dtype=np.result_type(np.float64, y.dtype))
    for j in range(n_query):
        predictions[j] = _rbf_predict_one(X_train, y, X_query[j], gamma)
    return predictions


class KernelRegression(BaseEstimator, RegressorMixin):
    """Nadaraya-Watson kernel regression with automatic bandwidth selection.

    This implements Nadaraya-Watson kernel regression with (optional) automatic
    bandwith selection of the kernel via leave-one-out cross-validation. Kernel
    regression is a simple non-parametric kernelized technique for learning
    a non-linear relationship between input variable(s) and a target variable.

    Parameters
    ----------
    kernel : string or callable, default="rbf"
        Kernel map to be approximated. A callable should accept two arguments
        and the keyword arguments passed to this object as kernel_params, and
        should return a floating point number.

    gamma : float, default=None
        Gamma parameter for the RBF ("bandwidth"), polynomial,
        exponential chi2 and sigmoid kernels. Interpretation of the default
        value is left to the kernel; see the documentation for
        sklearn.metrics.pairwise. Ignored by other kernels. If a sequence of
        values is given, one of these values is selected which minimizes
        the mean-squared-error of leave-one-out cross-validation.

    See also
    --------

    sklearn.metrics.pairwise.kernel_metrics : List of built-in kernels.
    """

    def __init__(self, kernel="rbf", gamma=None):
        self.kernel = kernel
        self.gamma = gamma

    def fit(self, X, y):
        """Fit the model

        Parameters
        ----------
        X : array-like of shape = [n_samples, n_features]
            The training input samples.

        y : array-like, shape = [n_samples]
            The target values

        Returns
        -------
        self : object
            Returns self.
        """
        self.X = X
        self.y = y

        if hasattr(self.gamma, "__iter__"):
            self.gamma = self._optimize_gamma(self.gamma)

        return self

    def predict(self, X):
        """Predict target values for X.

        Parameters
        ----------
        X : array-like of shape = [n_samples, n_features]
            The input samples.

        Returns
        -------
        y : array of shape = [n_samples]
            The predicted target value.
        """
        if self.kernel == "rbf":
            return _stable_rbf_predict(self.X, self.y, X, self.gamma)

        K = _pairwise_kernel_matrix(self.X, X, self.kernel, self.gamma)
        return _nadaraya_watson(K, self.y)

    def _optimize_gamma(self, gamma_values):
        # Select specific value of gamma from the range of given gamma_values
        # by minimizing mean-squared error in leave-one-out cross validation
        mse = np.empty_like(gamma_values, dtype=float)
        for i, gamma in enumerate(gamma_values):
            if self.kernel == "rbf":
                # Stable log-weight formulation so that large gamma values for
                # which all leave-one-out RBF weights underflow still yield a
                # finite, well-defined cross-validation error.
                log_K = _rbf_log_weights(self.X, self.X, gamma)
                np.fill_diagonal(log_K, -np.inf)  # leave-one-out
                log_max = np.max(log_K, axis=0)
                with np.errstate(invalid="ignore"):
                    K = np.exp(log_K - log_max[None, :])
                y_pred = _nadaraya_watson(K, self.y)
            else:
                K = _pairwise_kernel_matrix(self.X, self.X, self.kernel, gamma)
                np.fill_diagonal(K, 0)  # leave-one-out
                Ky = K * self.y[:, np.newaxis]
                y_pred = Ky.sum(axis=0) / K.sum(axis=0)
            mse[i] = ((y_pred - self.y) ** 2).mean()

        return gamma_values[np.nanargmin(mse)]
