"""The :mod:`sklearn.kernel_regressor` module implements the Kernel Regressor.
"""
# Author: Jan Hendrik Metzen <janmetzen@mailbox.de>
#
# License: BSD 3 clause

import numpy as np

from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.base import BaseEstimator, RegressorMixin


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

    gamma : float, sequence of floats, or None, default=None
        Gamma parameter for the RBF ("bandwidth"), polynomial,
        exponential chi2 and sigmoid kernels. Interpretation of the default
        value is left to the kernel; see the documentation for
        sklearn.metrics.pairwise. Ignored by other kernels. If a sequence of
        values is given, one of these values is selected which minimizes
        the mean-squared-error of leave-one-out cross-validation.

    Multi-output support
    --------------------
    ``y`` can be a one-dimensional array of shape ``(n_samples,)`` (single
    target; ``predict`` returns shape ``(n_queries,)`` as before) or a
    two-dimensional array of shape ``(n_samples, n_targets)``. In the latter
    case every target column is fitted and predicted as an independent
    single-target Nadaraya-Watson fit: the kernel weights are shared across
    channels for a fixed bandwidth but each channel only ever uses its own
    target values, so no numerical values are mixed between channels.
    ``predict`` then returns an array of shape ``(n_queries, n_targets)``.

    If ``gamma`` is a sequence of candidates and ``y`` has multiple columns,
    leave-one-out bandwidth selection is run independently for every target
    channel. Thus each channel is equivalent to a separate
    ``KernelRegression(gamma=gamma).fit(X, y[:, channel])`` call, including
    automatic bandwidth selection. The selected bandwidths are stored in
    ``self.gamma`` as a one-dimensional array with one entry per target.

    See also
    --------

    sklearn.metrics.pairwise.kernel_metrics : List of built-in kernels.
    """

    def __init__(self, kernel="rbf", gamma=None):
        self.kernel = kernel
        self.gamma = gamma

    @staticmethod
    def _is_gamma_grid(gamma):
        # A string is iterable but denotes a kernel/parameter value rather
        # than a grid of bandwidth candidates.
        return (
            gamma is not None
            and not isinstance(gamma, str)
            and hasattr(gamma, "__iter__")
        )

    def fit(self, X, y):
        """Fit the model

        Parameters
        ----------
        X : array-like of shape = [n_samples, n_features]
            The training input samples.

        y : array-like, shape = [n_samples] or [n_samples, n_targets]
            The target values. A two-dimensional ``y`` fits one independent
            kernel regressor per target column.

        Returns
        -------
        self : object
            Returns self.
        """
        self.X = X
        # ``np.array`` (unlike ``np.asarray``) also converts ndarray
        # subclasses such as ``np.matrix`` to a plain float64 ndarray, so the
        # per-channel indexing below always has the expected semantics.
        y = np.array(y, dtype=np.float64, copy=True)

        if y.ndim == 1:
            self.y = y
            if self._is_gamma_grid(self.gamma):
                # Preserve the original single-target contract: ``self.gamma``
                # is replaced by the selected scalar bandwidth.
                self.gamma = self._select_best_gamma(self.gamma, y)
        elif y.ndim == 2:
            self.y = y
            if self._is_gamma_grid(self.gamma):
                # One independent leave-one-out bandwidth selection per target
                # channel, exactly as if each column were fitted separately.
                self.gamma = self._select_gamma_per_output(self.gamma, y)
        else:
            raise ValueError(
                "y must be 1D (n_samples,) or 2D (n_samples, n_targets); "
                "got %dD array of shape %r" % (y.ndim, y.shape)
            )

        return self

    def predict(self, X):
        """Predict target values for X.

        Parameters
        ----------
        X : array-like of shape = [n_samples, n_features]
            The input samples (query points). The number of query points is
            independent of the number of training samples and target channels;
            prediction can therefore be performed on arbitrary query batches
            and the concatenated/reordered results are identical to a single
            call on the full query set.

        Returns
        -------
        y : array of shape = [n_queries] for a single target and
            [n_queries, n_targets] for a multi-output fit.
            The predicted target value(s).
        """
        y = self.y

        # sklearn's pairwise kernel validation rejects zero-row query sets;
        # return correctly shaped empty predictions directly so that arbitrary
        # query splits (including empty ones) stay well-defined.
        n_queries = len(X)
        if n_queries == 0:
            if y.ndim == 1:
                return np.empty(0, dtype=np.float64)
            return np.empty((0, y.shape[1]), dtype=np.float64)

        if y.ndim == 1:
            K = pairwise_kernels(self.X, X, metric=self.kernel, gamma=self.gamma)
            return self._nadaraya_watson(K, y)

        n_targets = y.shape[1]
        # After multi-output grid selection ``self.gamma`` is a 1D array of
        # per-channel bandwidths. Any other value (scalar/None) is shared by
        # all channels.
        per_output_gamma = self.gamma if (
            isinstance(self.gamma, np.ndarray) and self.gamma.ndim == 1
        ) else None

        if per_output_gamma is None:
            K = pairwise_kernels(self.X, X, metric=self.kernel, gamma=self.gamma)
            return np.column_stack(
                [self._nadaraya_watson(K, y[:, channel])
                 for channel in range(n_targets)]
            )

        predictions = []
        for channel in range(n_targets):
            K = pairwise_kernels(
                self.X, X, metric=self.kernel, gamma=per_output_gamma[channel]
            )
            predictions.append(
                self._nadaraya_watson(K, y[:, channel])
            )
        return np.column_stack(predictions)

    @staticmethod
    def _nadaraya_watson(K, y):
        """Nadaraya-Watson estimate for one target column.

        ``K`` has shape ``(n_train, n_query)`` where ``K[i, j]`` is the
        kernel between training point ``i`` and query point ``j``; ``y`` has
        shape ``(n_train,)``. Returns an array of shape ``(n_query,)``.

        This is the exact arithmetic of the original single-target
        ``predict``; routing every multi-output channel through this same
        helper guarantees that each channel is numerically equivalent to an
        independent single-target fit and that channels never mix.
        """
        return (K * y[:, None]).sum(axis=0) / K.sum(axis=0)

    def _optimize_gamma(self, gamma_values):
        """Select specific value of gamma from the range of given gamma_values
        by minimizing mean-squared error in leave-one-out cross validation.

        Kept for backwards compatibility with the original API. Operates on the
        stored target; for a multi-output fit the first column is used.
        """
        y = np.asarray(self.y, dtype=np.float64)
        if y.ndim == 2:
            y = y[:, 0]
        return self._select_best_gamma(gamma_values, y)

    def _select_best_gamma(self, gamma_values, y):
        """Run leave-one-out CV over ``gamma_values`` for one target column."""
        grid = np.asarray(list(gamma_values), dtype=np.float64)
        mse = np.empty(grid.shape, dtype=np.float64)
        for i, gamma in enumerate(grid):
            K = pairwise_kernels(self.X, self.X, metric=self.kernel,
                                 gamma=gamma)
            np.fill_diagonal(K, 0)  # leave-one-out
            y_pred = self._nadaraya_watson(K, y)
            mse[i] = ((y_pred - y) ** 2).mean()

        return grid[np.nanargmin(mse)]

    def _select_gamma_per_output(self, gamma_values, Y):
        """Select a bandwidth per target column via leave-one-out CV.

        The self-kernel matrices depend only on ``X`` and the candidate
        gamma, so they are computed once per candidate and reused for all
        channels.
        """
        grid = np.asarray(list(gamma_values), dtype=np.float64)

        loo_kernels = []
        for gamma in grid:
            K = pairwise_kernels(self.X, self.X, metric=self.kernel,
                                 gamma=gamma)
            np.fill_diagonal(K, 0)  # leave-one-out
            loo_kernels.append(K)

        selected = np.empty(Y.shape[1], dtype=np.float64)
        for channel in range(Y.shape[1]):
            y = Y[:, channel]
            mse = np.empty(grid.shape, dtype=np.float64)
            for i, K in enumerate(loo_kernels):
                y_pred = self._nadaraya_watson(K, y)
                mse[i] = ((y_pred - y) ** 2).mean()
            selected[channel] = grid[np.nanargmin(mse)]

        return selected
