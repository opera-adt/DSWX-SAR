import copy
import logging
import mimetypes
import os
import time

import cv2
from joblib import Parallel, delayed
import numpy as np
from osgeo import gdal
import scipy
from scipy import ndimage, stats
from scipy.optimize import curve_fit
from skimage.filters import (threshold_otsu,
                             threshold_multiotsu)
import gc
from sklearn.mixture import GaussianMixture
from skimage.segmentation import watershed
from scipy.stats import gaussian_kde
from threadpoolctl import threadpool_limits

from dswx_sar.common import _dswx_sar_util
from dswx_sar.common._dswx_sar_util import (
    iter_windows,
    create_gtiff_1band
)

logger = logging.getLogger('dswx_sar')


class BimodalityMetrics:
    '''Estimate metrics for bimodality'''

    def __init__(
        self,
        intensity_array,
        hist_min=-32,
        hist_max=-5,
        hist_num=200,
        gauss_dist_thres_bound=None,
        max_mean_separation=12.0,
    ):
        """Initialized BimodalityMetrics Class with intensity array

        Parameters
        ----------
        intensity_array : np.ndarray
            intensity array in linear scale
        hist_min : float
            minimum value to build histogram in dB
        hist_max : float
            maximum value to build histogram in dB
        hist_num : float
            number of histogram bins
        gauss_dist_thres_bound: list
            bound for threshold to fit the bimodal
            distribution
        """
        if gauss_dist_thres_bound is None:
            gauss_dist_thres_bound = [-18, 0]
        self.intensity_array = np.asarray(intensity_array, dtype=np.float32).flatten()
        self.fit_error = None
        self.max_mean_separation = max_mean_separation
        with np.errstate(divide="ignore", invalid="ignore"):
            int_db = 10.0 * np.log10(self.intensity_array)

        int_db = np.asarray(int_db, dtype=np.float32)
        int_db = np.round(int_db, 3).astype(np.float64)
        int_db = int_db[np.isfinite(int_db)]
        self.int_db = int_db

        bins_hist = np.linspace(hist_min,
                                hist_max,
                                hist_num + 1)

        self.counts, bins = np.histogram(int_db,
                                         bins=bins_hist,
                                         density=True)
        self.counts = np.asarray(self.counts, dtype=np.float64)
        self.bincenter = np.asarray((bins[:-1] + bins[1:]) / 2, dtype=np.float64)
        self.binstep = float(bins[2] - bins[1])

        # remove invalid values
        mask = (np.isnan(int_db)) | (np.isinf(int_db)) | (np.isinf(-int_db))
        int_db = int_db[np.invert(mask)]

        self.expected = None

        if len(int_db) >= 3:
            self.enough_number = True
            # Threshold for two Gaussian fitting
            self.threshold_global_otsu = threshold_otsu(int_db)

            # If the threshold is too low,
            # then apply multi-threshold algorithm
            if self.threshold_global_otsu < gauss_dist_thres_bound[0]:
                try:
                    multithreshold_global_otsu = \
                        threshold_multiotsu(int_db)

                    if any(multithreshold_global_otsu >=
                           gauss_dist_thres_bound[0]):
                        self.threshold_global_otsu_ind = \
                            np.where((multithreshold_global_otsu >
                                      gauss_dist_thres_bound[0]) &
                                     (multithreshold_global_otsu <
                                      gauss_dist_thres_bound[1]))
                        if self.threshold_global_otsu_ind[0]:
                            self.threshold_global_otsu = \
                                multithreshold_global_otsu[
                                    self.threshold_global_otsu_ind[0][0]]

                except ValueError:
                    logger.info('multiotsu method failed.')

            self.prob = self.counts * self.binstep

            # Initial values for curve fitting using threshold computed above
            left_sample = int_db[int_db < self.threshold_global_otsu]
            right_sample = int_db[int_db > self.threshold_global_otsu]
            if len(left_sample) > 0 and len(right_sample) > 0:
                mean_lt = np.nanmean(left_sample)
                mean_gt = np.nanmean(right_sample)
                std_lt = np.std(left_sample)
                std_gt = np.std(right_sample)
            else:
                mean_lt = self.threshold_global_otsu - 1
                mean_gt = self.threshold_global_otsu + 1
                std_lt, std_gt = 1, 1

            amp_lt_ind = np.abs(self.bincenter - mean_lt).argmin()
            amp_lt = self.prob[amp_lt_ind]
            amp_gt_ind = np.abs(self.bincenter - mean_gt).argmin()
            amp_gt = self.prob[amp_gt_ind]
            expected = (mean_lt, std_lt, amp_lt,
                        mean_gt, std_gt, amp_gt)
            self.expected = expected
            try:

                fit = self._fit_bimodal_deterministic(expected)

                self.params = fit["params"]
                self.first_mode = fit["first_mode"]
                self.second_mode = fit["second_mode"]
                self.fit_rss = fit["rss"]
                self.fit_score = fit["score"]

                self.simul_first = self.gauss(self.bincenter, *self.first_mode)
                self.simul_second = self.gauss(self.bincenter, *self.second_mode)
                self.simul_all = self.simul_first + self.simul_second
                self.optimization = True
            except Exception as e:
                self.fit_error = f"{type(e).__name__}: {e}"
                logger.info(
                    f"Bimodal curve fitting fails in BimodalityMetrics: "
                    f"{self.fit_error}"
                )
                self.optimization = False
        else:
            self.optimization = False
            self.enough_number = False
            self.expected = None

    def _fit_bimodal_deterministic(self, expected):
        """
        Deterministic multi-start bimodal Gaussian fitting.

        Keeps the original Chini/Gaussian-fit method, but avoids accepting
        platform-dependent local minima from a single curve_fit call.
        """
        self.fit_attempts = []
        x = np.asarray(self.bincenter, dtype=np.float64)
        y = np.asarray(self.prob, dtype=np.float64)

        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.round(y, 12).astype(np.float64)
        x = np.round(x, 6).astype(np.float64)

        # More physical bounds than 0~1 amplitude and sigma 1e-10~5.
        lower = np.array([-30, 0.05, 1e-4,
                        -30, 0.05, 1e-4], dtype=np.float64)
        upper = np.array([5, 3.5, 0.50,
                        5, 3.5, 0.50], dtype=np.float64)

        expected = np.asarray(expected, dtype=np.float64)
        expected = np.clip(expected, lower + 1e-6, upper - 1e-6)
        expected = np.round(expected, 12)

        # Deterministic alternative initial guesses.
        # These are not random. Same input -> same p0 list.
        p0_list = [expected]

        try:
            q10, q25, q50, q75, q90 = np.nanpercentile(self.int_db, [10, 25, 50, 75, 90])
            amp_max = max(float(np.nanmax(y)), 1e-4)

            p0_list.extend([
                [q25, 0.5, amp_max * 0.5, q75, 0.5, amp_max * 0.5],
                [q10, 0.8, amp_max * 0.4, q75, 0.8, amp_max * 0.4],
                [q25, 1.0, amp_max * 0.4, q90, 1.0, amp_max * 0.4],
                [q10, 1.5, amp_max * 0.3, q90, 1.5, amp_max * 0.3],
                [q50 - 1.0, 0.7, amp_max * 0.4, q50 + 1.0, 0.7, amp_max * 0.4],
            ])
        except Exception:
            pass

        best = None

        # Limit BLAS threads once for all attempts: entering
        # threadpool_limits scans the loaded libraries, which is costly
        # when it is repeated for every curve_fit call.
        with threadpool_limits(limits=1):
            for attempt_index, p0 in enumerate(p0_list):
                p0 = np.asarray(p0, dtype=np.float64)
                p0 = np.clip(p0, lower + 1e-6, upper - 1e-6)
                p0 = np.round(p0, 12)

                try:
                    params, _ = curve_fit(
                        self.bimodal,
                        x,
                        y,
                        p0=p0,
                        bounds=(lower, upper),
                        method="trf",
                        max_nfev=20000,
                        ftol=1e-10,
                        xtol=1e-10,
                        gtol=1e-10,
                        x_scale="jac",
                    )

                    params = np.asarray(params, dtype=np.float64)

                    if not np.all(np.isfinite(params)):
                        continue

                    # Sort modes by mean.
                    if params[0] > params[3]:
                        first = params[3:6]
                        second = params[0:3]
                    else:
                        first = params[0:3]
                        second = params[3:6]

                    m1, s1, a1 = first
                    m2, s2, a2 = second
                    sep = abs(m2 - m1)

                    # Physical validity guard.
                    fit_valid = (
                        0.05 <= s1 <= 3.5
                        and 0.05 <= s2 <= 3.5
                        and 1e-4 <= a1 <= 0.50
                        and 1e-4 <= a2 <= 0.50
                        and sep >= 0.3
                        and (
                            self.max_mean_separation is None
                            or sep <= self.max_mean_separation
                        )
                    )

                    if not fit_valid:
                        self.fit_attempts.append(
                            {
                                "attempt": attempt_index,
                                "status": "invalid_parameters",
                                "params": params.tolist(),
                                "separation": float(sep),
                            }
                        )
                        continue

                    residual = y - self.bimodal(x, *params)
                    rss = float(np.sum(residual ** 2))
                    self.fit_attempts.append(
                        {
                            "attempt": attempt_index,
                            "status": "valid_fit",
                            "params": params.tolist(),
                            "rss": rss,
                        }
                    )
                    # Canonical score:
                    # round RSS so tiny platform differences do not change
                    # the winner.
                    rss_key = round(rss, 12)

                    # Tie-breaker prefers more balanced, narrower, ordered
                    # solution.
                    balance = abs(np.log((a1 + 1e-12) / (a2 + 1e-12)))
                    width_sum = s1 + s2
                    sep_key = -sep

                    score = (
                        rss_key,
                        round(balance, 6),
                        round(width_sum, 6),
                        round(sep_key, 6),
                    )

                    if best is None or score < best["score"]:
                        best = {
                            "params": params,
                            "first_mode": first,
                            "second_mode": second,
                            "rss": rss,
                            "score": score,
                        }

                except Exception as e:
                    self.fit_attempts.append(
                        {
                            "attempt": attempt_index,
                            "status": "exception",
                            "error": f"{type(e).__name__}: {e}",
                            "initial_parameters": p0.tolist(),
                        }
                    )
                    continue
        if best is None:
            raise RuntimeError("All deterministic bimodal curve fits failed.")

        return best
    def gauss(self, array, mu, sigma, amplitude):
        """ Calculate the value of a Gaussian (normal) function.

        Parameters
        ----------
        array : float or array-like
            The value(s) at which to evaluate the Gaussian.
        mu: float
            The mean of the Gaussian.
        sigma: float
            The standard deviation of the Gaussian.
        amplitude: float
            Amplitude of the Gaussian.

        Returns
        ----------
        float or array-like
            The value(s) of the Gaussian function at x.
        """
        return amplitude * np.exp(-(array - mu)**2 / 2 / sigma ** 2)

    def bimodal(self, array, mu1, sigma1, amplitud1,
                mu2, sigma2, amplitud2):
        """ Calculate the value of a bimodal Gaussian (normal) function.

        Parameters
        ----------
        array : float or array-like
            The value(s) at which to evaluate the Gaussian.
        mu1: float
            The mean of the first Gaussian.
        sigma1: float
            The standard deviation of the first Gaussian.
        amplitud1: float
            Amplitude of the first Gaussian.
        mu2: float
            The mean of the second Gaussian.
        sigma2: float
            The standard deviation of the second Gaussian.
        amplitud2: float
            Amplitude of the second Gaussian.

        Returns
        -------
        float or array-like
            The value(s) of the Gaussian function at x.
        """
        return self.gauss(array, mu1, sigma1, amplitud1) + \
            self.gauss(array, mu2, sigma2, amplitud2)

    def compute_ashman(self):
        """Compute the Ashman coefficient for bimodality estimation.

        This method calculates the Ashman coefficient,
        which is a measure of bimodality,
        based on the first and second distributions of the input histogram.

        Returns
        -------
            float: The computed Ashman coefficient.

        """
        numerator = np.sqrt(2) * np.abs(self.first_mode[0]
                                        - self.second_mode[0])
        denominator = np.sqrt(self.first_mode[1] ** 2
                              + self.second_mode[1] ** 2)
        ashman_coeff = numerator / denominator
        return ashman_coeff

    def compute_bhc(self):
        """
        Compute the Bhattacharyya coefficient for bimodality estimation.

        This method calculates the Bhattacharyya coefficient, which is
        a measure of bimodality, based on
        the normalized histograms of simulated and observed data.

        Returns:
        ----------
            float: The computed Bhattacharyya coefficient.
        """
        simul_all_norm = self.simul_all / np.sum(self.simul_all)
        counts_norm = self.counts / np.sum(self.counts)
        bhc_coeff = np.sum(np.sqrt(simul_all_norm * counts_norm))
        return bhc_coeff

    def compute_surface_ratio(self):
        """Compute the Surface Ratio coefficient
        for bimodality estimation.

        This method calculates the Surface Ratio coefficient,
        which is a measure of bimodality, based on
        the areas under the first and second modes of
        the simulated data histograms.

        Returns:
        ----------
            surface_ratio_coeff: float
                The computed Surface Ratio coefficient.
        """
        area_first = np.sum(self.simul_first)
        area_second = np.sum(self.simul_second)
        surface_ratio_coeff = np.nanmin([area_first, area_second]) / \
            np.max([area_first, area_second])
        return surface_ratio_coeff

    def compute_bc_coefficient(self):
        """Compute the BC coefficient for bimodality estimation.

        This method calculates the BC coefficient,
        which is a measure of bimodality,
        based on the skewness and kurtosis of the input data.

        Returns
        -------
            bc_coeff: float
                The computed BC coefficient.
      """
        sample_size = len(self.int_db)
        skewness_sq = stats.skew(self.int_db,
                                 nan_policy='omit',
                                 bias=False) ** 2
        kurtosis = stats.kurtosis(self.int_db,
                                  nan_policy='omit',
                                  bias=False)
        adjustment = 3 * ((sample_size - 1) ** 2) / (
            sample_size - 2) / (sample_size - 3)
        bc_coeff = (skewness_sq + 1) / (kurtosis + adjustment)
        return bc_coeff

    def compute_bimodality(self):
        """
        Compute the bimodality coefficient based on histogram analysis.

        This method estimates the bimodality coefficient,
        which measures the degree of bimodality in the
        input data. It uses histogram analysis to identify
        the bin corresponding to the valley between the
        two modes of the data. Then, it calculates the bimodality
        coefficient based on the mean values and
        probabilities of the two modes.

        Returns
        -------
            sigma_b: float
                The computed bimodality coefficient.
        """
        try:
            local_left_ind = np.argmax(self.simul_first)
            local_right_ind = np.argmax(self.simul_second)

            if self.simul_first.ndim == 1:
                start_ind = max(0, local_left_ind - 1)
                end_ind = min(local_right_ind, len(self.simul_all))
            else:
                start_ind = max(0, local_left_ind[0] - 1)
                end_ind = min(local_right_ind[0], len(self.simul_all))

            local_min_ind = np.argmin(self.simul_all[start_ind:end_ind]) + \
                start_ind

            value = self.bincenter[local_min_ind]
            cand_lte = self.bincenter <= value
            cand_gte = self.bincenter >= value

            # if values are one of the bounds, int_db[slice] yields
            # empty array. we cannot compute sigma_b in this way.
            if self.int_db[self.int_db <= value].size > 0 and \
               self.int_db[self.int_db >= value].size > 0:
                meanp_lte = np.nanmean(self.int_db[self.int_db <= value])
                meanp_gte = np.nanmean(self.int_db[self.int_db >= value])
                probp_lte = np.nansum(self.counts[cand_lte]) * self.binstep
                probp_gte = np.nansum(self.counts[cand_gte]) * self.binstep

                var_all = np.nanvar(self.int_db)
                sigma_b = probp_lte * probp_gte * \
                    ((meanp_lte - meanp_gte) ** 2) / var_all
            else:
                sigma_b, _ = estimate_bimodality(self.int_db)
        except ValueError:
            sigma_b, _ = estimate_bimodality(self.int_db)

        return sigma_b

    @staticmethod
    def _clip_outliers_iqr(x, k=3.0):
        x = np.asarray(x)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return x
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lo = q1 - k * iqr
        hi = q3 + k * iqr
        return x[(x >= lo) & (x <= hi)]

    @staticmethod
    def _kde_num_peaks(xs, ys):
        """Return number of local maxima and their indices in ys."""
        if ys.size < 3:
            return 1, np.array([], dtype=int)
        dy = np.diff(ys)
        s = np.sign(dy)
        s[s == 0] = 1
        # peak at i when slope goes + -> -
        peak_idx = np.where((np.hstack([0, s[:-1]]) > 0) & (s < 0))[0]
        return peak_idx.size, peak_idx

    @staticmethod
    def _valley_depth_between(xs, ys, p1_x, p2_x):
        """Depth of the lowest valley between two peak x-positions, normalized to max peak density."""
        lo, hi = sorted([p1_x, p2_x])
        mask = (xs >= lo) & (xs <= hi)
        if mask.sum() < 3:
            return np.nan
        min_between = ys[mask].min()
        d1 = ys[np.argmin(np.abs(xs - p1_x))]
        d2 = ys[np.argmin(np.abs(xs - p2_x))]
        denom = max(d1, d2)
        if denom <= 0:
            return np.nan
        return 1.0 - (min_between / denom)

    # ---------------- NEW: GMM + BIC metric ----------------
    def fit_gmm_bic(self,
                    min_n=40,
                    clip_iqr_k=3.0,
                    bic_thresh=-10.0,
                    d_thresh=1.5,
                    min_weight=0.10,
                    random_state=0):
        """
        Fit 1- and 2-comp GMM to dB values and compute ΔBIC and Ashman's D.
        Stores results on self: gmm_delta_bic, gmm_means_db, gmm_sds_db,
        gmm_weights, gmm_ashman_D, gmm_ok
        """
        x = self._clip_outliers_iqr(self.int_db, k=clip_iqr_k)
        self.gmm_ok = False
        self.gmm_delta_bic = None
        self.gmm_means_db = None
        self.gmm_sds_db = None
        self.gmm_weights = None
        self.gmm_ashman_D = None

        if x.size < min_n:
            return {
                "ok": False,
                "reason": f"Too few samples (n={x.size} < {min_n})"
            }

        try:
            with threadpool_limits(limits=1):

                X = x.reshape(-1, 1)
                gm1 = GaussianMixture(n_components=1, covariance_type="full",
                                    random_state=random_state).fit(X)
                gm2 = GaussianMixture(n_components=2, covariance_type="full",
                                    random_state=random_state).fit(X)
                bic1, bic2 = gm1.bic(X), gm2.bic(X)
                delta_bic = bic2 - bic1  # negative favors 2 comps

                means = gm2.means_.ravel()
                order = np.argsort(means)
                means = means[order]
                covs = gm2.covariances_.ravel()[order]
                sds = np.sqrt(covs)
                weights = gm2.weights_[order]

                # Ashman's D
                D = np.sqrt(2.0) * abs(means[1] - means[0]) / np.sqrt(sds[0]**2 + sds[1]**2)

                self.gmm_delta_bic = float(delta_bic)
                self.gmm_means_db = means.tolist()
                self.gmm_sds_db = sds.tolist()
                self.gmm_weights = weights.tolist()
                self.gmm_ashman_D = float(D)

                self.gmm_ok = (delta_bic < bic_thresh) and (D >= d_thresh) and (weights.min() >= min_weight)
                return {
                    "ok": bool(self.gmm_ok),
                    "delta_bic": float(delta_bic),
                    "ashman_D": float(D),
                    "means_db": self.gmm_means_db,
                    "sds_db": self.gmm_sds_db,
                    "weights": self.gmm_weights
                }
        except Exception as e:
            return {"ok": False, "reason": f"GMM failed: {e}"}

    # ---------------- NEW: KDE peaks + (optional) bootstrap ----------------
    def kde_peaks(self,
                  grid=256,
                  clip_iqr_k=3.0,
                  valley_depth_thresh=0.20,
                  bootstrap=0,
                  bootstrap_frac_thresh=0.60,
                  random_state=0):
        """
        KDE on dB values; count peaks and measure valley depth between top two peaks.
        Stores results on self: kde_num_peaks, kde_valley_depth, kde_bootstrap_frac, kde_ok
        """
        rng = np.random.default_rng(random_state)
        x = self._clip_outliers_iqr(self.int_db, k=clip_iqr_k)

        self.kde_ok = False
        self.kde_num_peaks = None
        self.kde_valley_depth = None
        self.kde_bootstrap_frac = None

        if x.size < 10:
            return {"ok": False, "reason": f"Too few samples for KDE (n={x.size})"}

        try:
            with threadpool_limits(limits=1):  # KDE also calls BLAS via NumPy

                kde = gaussian_kde(x)
                xs = np.linspace(x.min(), x.max(), grid)
                ys = kde(xs)
                n_peaks, peak_idx = self._kde_num_peaks(xs, ys)

                vd = None
                if n_peaks >= 2:
                    # pick two highest peaks by density value
                    top2 = peak_idx[np.argsort(ys[peak_idx])[-2:]]
                    p1_x, p2_x = xs[top2[0]], xs[top2[1]]
                    vd = float(self._valley_depth_between(xs, ys, p1_x, p2_x))

                frac = None
                kde_ok = (n_peaks >= 2) and (
                    vd is None or np.isnan(vd) or vd >= valley_depth_thresh
                )
                # The bootstrap can only confirm a KDE that already shows
                # two peaks. If it does not, kde_ok is False whatever the
                # bootstrap gives, so skip it (it is the costliest step).
                if bootstrap and x.size >= 10 and kde_ok:
                    cnt = 0
                    for _ in range(bootstrap):
                        xb = rng.choice(x, size=x.size, replace=True)
                        kde_b = gaussian_kde(xb)
                        ys_b = kde_b(xs)
                        n_b, _ = self._kde_num_peaks(xs, ys_b)
                        cnt += (n_b >= 2)
                    frac = cnt / bootstrap

                self.kde_num_peaks = int(n_peaks)
                self.kde_valley_depth = vd
                self.kde_bootstrap_frac = frac

                boot_ok = (frac is None) or (frac >= bootstrap_frac_thresh)
                self.kde_ok = bool(kde_ok and boot_ok)

                return {
                    "ok": self.kde_ok,
                    "num_peaks": int(n_peaks),
                    "valley_depth": vd,
                    "bootstrap_frac": frac
                }
        except Exception as e:
            return {"ok": False, "reason": f"KDE failed: {e}"}

    # ---------------- NEW: convenient aggregator ----------------
    def get_extended_metrics(self):
        """
        Return a dict with BOTH legacy and new (GMM/KDE) metrics, if available.
        Does not compute new ones—call fit_gmm_bic() / kde_peaks() first if you need them.
        """
        out = {}
        # legacy (only if already computed)
        try:
            ashman, bhc, surface_ratio, bm_coeff, bc_coeff = self.get_metric()
            out.update({
                "ashman_legacy": ashman,
                "bhattacharyya": bhc,
                "surface_ratio": surface_ratio,
                "bimodality_coeff": bm_coeff,
                "bc_coeff": bc_coeff
            })
        except Exception:
            pass

        # new
        out.update({
            "gmm_delta_bic": getattr(self, "gmm_delta_bic", None),
            "gmm_ashman_D": getattr(self, "gmm_ashman_D", None),
            "gmm_means_db": getattr(self, "gmm_means_db", None),
            "gmm_sds_db": getattr(self, "gmm_sds_db", None),
            "gmm_weights": getattr(self, "gmm_weights", None),
            "kde_num_peaks": getattr(self, "kde_num_peaks", None),
            "kde_valley_depth": getattr(self, "kde_valley_depth", None),
            "kde_bootstrap_frac": getattr(self, "kde_bootstrap_frac", None),
        })
        return out
    def compute_metric_extended(self,
                       ashman_flag=True,
                       bm_flag=True,
                       surface_ratio_flag=True,
                       bc_flag=True,
                       thresholds=None,
                       use_gmm=False,
                       use_kde=False,
                       gmm_params=None,
                       kde_params=None):
        """
        Compute the bimodality decision.

        Legacy metrics behave exactly as before.
        If use_gmm/use_kde are True, we first try those fast checks and
        short-circuit to True when strong evidence is found.

        thresholds: [ashman, bhattacharyya(BHC), surface_ratio, bm_coeff]
        """
        if thresholds is None:
            thresholds = [1.5, 0.97, 0.1, 0.7]

        # ---- NEW: fast pre-checks (optional) ----
        if self.enough_number:
            if use_gmm:
                gp = gmm_params or {}
                gmm_res = self.fit_gmm_bic(**gp)
                if gmm_res.get("ok", False):
                    return True

            if use_kde:
                kp = kde_params or {}
                kde_res = self.kde_peaks(**kp)
                if kde_res.get("ok", False):
                    return True

        # ---- ORIGINAL logic unchanged below ----
        if self.enough_number:
            if self.optimization and len(self.int_db) > 4:
                (ashman, bhc, surface_ratio,
                 bm_coeff, bc_coeff) = self.get_metric()

                bm_coeff_bool = bm_flag and \
                    (bm_coeff is None or bm_coeff > thresholds[3])
                ashman_bool = ashman_flag and \
                    (ashman is None or ashman > thresholds[0])
                surface_ratio_bool = surface_ratio_flag and \
                    (surface_ratio is None or surface_ratio > thresholds[2])
                bc_coeff_bool = bc_flag and \
                    (bc_coeff is None or bc_coeff > 5/9)

                bimodal_metrics = (int(ashman_bool) +
                                   int(bm_coeff_bool) +
                                   int(bc_coeff_bool))

                bool_set = [(bimodal_metrics >= 2) or
                            (ashman > 3),
                            surface_ratio_bool]

                return all(bool_set)
            else:
                # fallback path you already had
                bt_max, ad_max = estimate_bimodality(self.int_db)
                return (bt_max > thresholds[3]) & (ad_max > 1.5)

        return False

    def compute_metric(self,
                       ashman_flag=True,
                       bm_flag=True,
                       surface_ratio_flag=True,
                       bc_flag=True,
                       thresholds=None):
        """
        Compute the bimodality metric for the given data.

        This method computes the bimodality metric based on different
        criteria and thresholds. It takes several flags to control
        the computation of specific metrics. If optimization is enabled,
        it uses pre-computed metrics stored in the object's attributes.
        Otherwise, it calculates the bimodality metric using the
        `estimate_bimodality` function.

        Parameters
        ----------
        ashman_flag : bool
            Flag to indicate whether to consider
            the Ashman coefficient in the metric.
        bm_flag : bool
            Flag to indicate whether to consider
            the bimodality coefficient in the metric.
        surface_ratio_flag : bool
            Flag to indicate whether to consider
            the surface ratio in the metric.
        bc_flag : bool
            Flag to indicate whether to consider
            the BC coefficient in the metric.
        thresholds : list
            A list containing threshold values
            for different metrics. # ashman, bhc, surface_ratio, bm

        Returns
        -------
        bimodality_flag : bool
            A boolean value indicating whether the data satisfies
            the bimodality condition based on the
            selected metrics and thresholds.
        """
        if thresholds is None:
            thresholds = [1.5, 0.97, 0.1, 0.7]
        ashman, surface_ratio, bm_coeff, bc_coeff = \
            (None, None, None, None)
        bimodality_flag = False

        if self.enough_number:
            if self.optimization and len(self.int_db) > 4:
                (ashman, bhc, surface_ratio,
                 bm_coeff, bc_coeff) = self.get_metric()

                sigma_bound_hit = False
                try:
                    sigmas = [
                        float(self.first_mode[1]),
                        float(self.second_mode[1]),
                    ]
                    sigma_bound_hit = any(s >= 4.99 for s in sigmas)
                except Exception:
                    sigma_bound_hit = False

                unstable_chini_fit = (
                    (not np.isfinite(ashman)) or
                    (not np.isfinite(surface_ratio)) or
                    ((ashman > 10) and (surface_ratio < 0.01)) or
                    sigma_bound_hit
                )

                if unstable_chini_fit:
                    return False

                degenerate_fit = (
                    (not np.isfinite(ashman)) or
                    (not np.isfinite(surface_ratio)) or
                    (surface_ratio < 1e-6) or
                    (ashman > 10) or
                    sigma_bound_hit
                )

                if degenerate_fit:
                    bt_max, ad_max = estimate_bimodality(self.int_db)

                    bimodality_flag = (
                        np.isfinite(bt_max) and
                        np.isfinite(ad_max) and
                        (bt_max > thresholds[3]) and
                        (ad_max > thresholds[0])
                    )

                    return bool(bimodality_flag)
                # Check if the data satisfies the conditions for bimodality
                EPS_ASHMAN = 0.05
                EPS_BM = 0.02
                EPS_SURFACE = 0.02
                EPS_BC = 0.01

                bm_coeff_bool = bm_flag and (
                    bm_coeff is not None and bm_coeff > thresholds[3] + EPS_BM
                )

                ashman_bool = ashman_flag and (
                    ashman is not None and ashman > thresholds[0] + EPS_ASHMAN
                )

                surface_ratio_bool = surface_ratio_flag and (
                    surface_ratio is not None and surface_ratio > thresholds[2] + EPS_SURFACE
                )

                bc_coeff_bool = bc_flag and (
                    bc_coeff is not None and bc_coeff > 5 / 9 + EPS_BC
                )
                bimodal_metrics = (int(ashman_bool) +
                                   int(bm_coeff_bool) +
                                   int(bc_coeff_bool))
                # If more than two metric satisfied are higher than threshold
                # or ashman coefficient is higher than 3
                # and surface ratio is higher than threshold
                bool_set = [(bimodal_metrics >= 2) or
                            (ashman > 3),
                            surface_ratio_bool]

                if all(element for element in bool_set):
                    bimodality_flag = True
            else:
                # If optimization fails, then apply alternative way
                # Compute bimodality using the estimate_bimodality function
                bt_max, ad_max = estimate_bimodality(self.int_db)
                if (bt_max > thresholds[3]) & (ad_max > 1.5):
                    bimodality_flag = True

        return bimodality_flag

    def get_metric(self):
        """
        Calculate bimodality metrics based on the optimization flag.

        Returns:
            list: A list containing bimodality metrics.
            The list has the following elements:
                - ashman (float): The Ashman coefficient.
                - bhc (float): The Bhattacharyya coefficient.
                - surface_ratio (float): The surface ratio.
                - bm_coeff (float): The bimodality coefficient.
                - bc_coeff (float): The bc coefficient.
        """
        if self.optimization:
            ashman = self.compute_ashman()
            bhc = self.compute_bhc()
            surface_ratio = self.compute_surface_ratio()
            bm_coeff = self.compute_bimodality()
            bc_coeff = self.compute_bc_coefficient()
        else:
            ashman = 0
            bhc = 0
            surface_ratio = 0
            bm_coeff, _ = estimate_bimodality(self.int_db)
            bc_coeff = self.compute_bc_coefficient()

        return ashman, bhc, surface_ratio, bm_coeff, bc_coeff


def estimate_bimodality(array,
                        min_im=-30,
                        max_im=5,
                        numstep=100):
    ''' Quantify bimodal distribution from the histogram

    Parameters
    ----------
    array : numpy.ndarray
        intensity array
    min_im : float
        minimum range for histogram
    max_im : float
        maximum range for histogram
    numstep : integer
        number of histogram bins

    Returns
    -------
    sigma_max : float
        maximum value for estimated bimodality
    ad_max : numpy.ndarray
        maximum value for estimated bimodality
    '''
    array = array[np.invert(np.isnan(array)) & np.invert(np.isinf(array))]
    hist_bin = np.linspace(min_im, max_im, numstep + 1)
    counts, bins = np.histogram(array,
                                bins=hist_bin,
                                density=False)

    bincenter = (bins[:-1] + bins[1:]) / 2

    # smooth histogram by applying gaussian filter
    counts_smooth = scipy.signal.convolve(counts,
                                          [0.2261, 0.5478, 0.2261],
                                          'same')
    sigma_max = np.nan
    ad_max = np.nan

    if len(array) > 2:

        std_int = np.nanstd(array, ddof=1)**2

        sigma_b = np.zeros_like(bincenter)
        ads = np.zeros_like(bincenter)
        countsum = np.nansum(counts_smooth)

        for bin_idx, value in enumerate(bincenter):
            cand_left = bincenter <= value
            cand_right = bincenter >= value

            if np.any(cand_left):
                left_sum = np.nansum(counts_smooth[cand_left])
            else:
                left_sum = hist_bin[0]

            if np.any(cand_right):
                right_sum = np.nansum(counts_smooth[cand_right])
            else:
                right_sum = hist_bin[-1]

            # when number of histogram bin is not zero
            if left_sum > 0 and right_sum > 0:
                if np.any(cand_left):
                    meanp_left = \
                        np.nansum(counts_smooth[cand_left] *
                                  bincenter[cand_left]) \
                        / left_sum
                    stdp_left = np.sqrt(
                        np.nansum(
                            counts_smooth[cand_left]
                            * (bincenter[cand_left] - meanp_left) ** 2
                        )
                        / left_sum
                    )
                    probp_left = np.nansum(counts_smooth[cand_left]) / countsum

                else:
                    meanp_left, stdp_left, probp_left = 0, 0, 0

                if np.any(cand_right):
                    meanp_right = \
                        np.nansum(counts_smooth[cand_right] *
                                  bincenter[cand_right]) \
                        / right_sum
                    stdp_right = np.sqrt(
                        np.nansum(
                            counts_smooth[cand_right]
                            * (bincenter[cand_right] - meanp_right) ** 2
                        )
                        / right_sum
                    )
                    probp_right = \
                        np.nansum(counts_smooth[cand_right]) / countsum
                else:
                    meanp_right, stdp_right, probp_right = 0, 0, 0

                sigma_b[bin_idx] = probp_left * probp_right * (
                    (meanp_left - meanp_right)**2) / std_int
                ads[bin_idx] = np.sqrt(2) * (
                    np.abs(meanp_left - meanp_right)) / np.sqrt(
                    (stdp_left ** 2 + stdp_right ** 2))

        sigma_max = np.nanmax(sigma_b)
        ad_max = np.nanmax(ads)

    return sigma_max, ad_max


def label_water_with_narrow_connections_split(
    water_mask,
    opening_size=3,
):
    """Split narrow connections while preserving every input water pixel.

    Return the same four outputs used from connectedComponentsWithStats.
    Centroids are returned as None because the caller does not use them.
    """
    if opening_size < 1 or opening_size % 2 == 0:
        raise ValueError("opening_size must be a positive odd integer")

    water = np.ascontiguousarray(water_mask, dtype=np.uint8)

    n_original, original_labels, original_stats, _ = (
        cv2.connectedComponentsWithStats(water, connectivity=8)
    )

    if n_original == 1 or opening_size == 1:
        return n_original, original_labels, original_stats, None

    # Opening is used only to create markers.
    cores = cv2.morphologyEx(
        water,
        cv2.MORPH_OPEN,
        np.ones((opening_size, opening_size), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    n_markers, markers = cv2.connectedComponents(cores, connectivity=8)

    # Small/thin components may disappear during opening.
    # Give each such original component a marker so it is preserved.
    has_marker = np.zeros(n_original, dtype=bool)
    has_marker[np.unique(original_labels[cores != 0])] = True

    missing = np.flatnonzero(~has_marker)
    missing = missing[missing != 0]

    # Cores are a subset of water, so each marker belongs to exactly one
    # original component. Once missing components get one fallback marker,
    # equal marker/component counts mean that watershed cannot split anything.
    if n_markers - 1 + missing.size == n_original - 1:
        return n_original, original_labels, original_stats, None

    fallback = np.zeros(n_original, dtype=np.int32)
    fallback[missing] = np.arange(
        n_markers,
        n_markers + missing.size,
        dtype=np.int32,
    )
    np.maximum(markers, fallback[original_labels], out=markers)

    # Preserve global queue ordering whenever a split is required. Removing
    # other markers or cropping can change equal-priority watershed ties.
    labels = watershed(
        np.zeros(water.shape, dtype=np.uint8),
        markers=markers,
        mask=water != 0,
        connectivity=np.ones((3, 3), dtype=bool),
        watershed_line=False,
    ).astype(np.int32, copy=False)

    # Rebuild the OpenCV stats layout expected by the existing code:
    # LEFT, TOP, WIDTH, HEIGHT, AREA.
    n_labels = int(labels.max()) + 1
    stats = np.zeros((n_labels, 5), dtype=np.int32)
    stats[:, cv2.CC_STAT_AREA] = np.bincount(
        labels.ravel(), minlength=n_labels
    )

    for label_id, bounds in enumerate(ndimage.find_objects(labels), start=1):
        if bounds is None:
            continue

        ys, xs = bounds
        stats[label_id, :4] = (
            xs.start,
            ys.start,
            xs.stop - xs.start,
            ys.stop - ys.start,
        )

    return n_labels, labels, stats, None


def _component_window(bounds, startline, blocksize):
    """Return the block-relative window of a component and local bounds.

    This reproduces the clipping done in process_dark_land_component and
    process_bright_water_component, so that only the component window (not
    the whole block) is passed to each job.

    Parameters
    ----------
    bounds : list
        [x_start, x_end, y_start, y_end]; y is in full-image lines.
    startline : int
        First line of the block in the full image.
    blocksize : int
        Number of lines in the block.

    Returns
    -------
    rows, cols : slice
        Window in block coordinates.
    local_bounds : list
        Bounds of the window relative to itself, to be used with
        startline=0 and blocksize=number of window lines.
    """
    x_start, x_end, y_start, y_end = bounds
    y_end = min(y_end, blocksize + startline)
    y_start = max(y_start, startline)
    rows = slice(y_start - startline, y_end - startline)
    cols = slice(x_start, x_end)
    local_bounds = [0, x_end - x_start, 0, y_end - y_start]
    return rows, cols, local_bounds


def _component_bands(bands_block, pol_ind, rows, cols):
    """Crop one polarization of the block to the component window."""
    if bands_block.ndim == 2:
        bands_block = bands_block[np.newaxis, :, :]
    return bands_block[pol_ind:pol_ind + 1, rows, cols]


def process_dark_land_component(args):
    """
    Process a dark land component and compute bimodality metric.

    This function takes a set of input arguments and processes
    a dark land component using various raster datasets such as
    landcover, intensity bands, binary water mask, land areas,
    and labeled water elements. It computes the bimodality metric
    for the component based on certain conditions and returns the
    results.

    Parameters
    ----------
    args : tuple
        A tuple containing the following elements:
            - i: int
                The index of the dark land component.
            - sizes: int
                The size of the dark land component in pixels.
            - bounds: tuple
                The bounding box of the component
                (row, col, width, height).
            - ref_land_block: np.ndarray
                numpy array to the raster dataset representing land areas.
            - pol_ind: int
                Index of the polarization band to process.
            - bands_block: np.ndarray
                numpy array of the intensity bands raster dataset.
            - water_label_block: np.ndarray
                numpy array of the labeled water elements raster dataset.
            - thresholds: list
                List of the thresholds to determine bimodality.
            - minimum_pixel (int): minimum number of pixels to accept
              as water bodies.
            - debug_mode: boolean
                Flag indicating whether to enable debug mode.
            - startline: int
                start line of the block
            - blocksize: int
                block size of the data

    Returns
    -------
    tuple:
        A tuple containing the results for the dark land component:
            - i (int): The index of the dark land component.
            - bimodality_array_i (bool): True if bimodality metric
              is computed successfully,
              False otherwise.
            - ref_land_portion (float): The portion of the land within
              binary water elements.
            - metric_output_i (numpy.ndarray): An array of size 5
              containing metric output
              values if debug_mode is True, otherwise, it contains zeros.
    """
    (i, sizes, bounds, ref_land_block,
     pol_ind, bands_block, water_label_block, thresholds,
     minimum_pixel, debug_mode, extend_enabled, startline, blocksize) = args

    bounds[3] = min(bounds[3], blocksize+startline)
    bounds[2] = max(bounds[2], startline)
    # bounding box covering the water
    x_off, _, y_off, _ = bounds
    width = bounds[1] - bounds[0]
    height = bounds[3] - bounds[2]

    # Assign the datasets to their respective variables
    # landcover, bands, ref_land, water_label = raster_datasets
    if bands_block.ndim == 2:
        bands_block = np.expand_dims(bands_block, axis=0)

    bands = bands_block[pol_ind,
                        y_off-startline:y_off+height-startline,
                        x_off:x_off+width]
    ref_land = ref_land_block[y_off-startline:y_off+height-startline,
                              x_off:x_off+width]
    water_label = water_label_block[
        y_off-startline:y_off+height-startline,
        x_off:x_off+width]
    if bands.ndim == 2:
        bands = bands[np.newaxis, :, :]
    # Identify out of boundary areas.
    out_boundary = (np.isnan(np.sum(bands, axis=0)) == 0) & (water_label == 0)

    # Prepare array for 5 metrics
    metric_output_i = np.zeros(5)
    watermask = water_label == i + 1

    # water mask == 1 represents areas where water is located from
    # previous step. landcover == 0  is the no-data area
    # (landcover != 0)) may need to be added
    mask = np.array((watermask == 1))

    # ref_land consists of 0 and 1 values
    ref_land_masked = ref_land[mask]
    # compute the portion of the land within binary water elements
    ref_land_portion = np.nanmean(ref_land_masked)

    # estimate bimodality only when pixel size is larger than 4
    # and ref_land_portion
    if sizes >= minimum_pixel and not np.isnan(ref_land_portion):

        # process only when land is dominant
        if ref_land_portion > 0.8:
            margin = int((np.sqrt(2) - 1.2) * np.sqrt(sizes))
            if margin == 0:
                margin = 1
            # apply dilation to binary image
            mask_buffer = ndimage.binary_dilation(watermask == 1,
                                                  iterations=margin,
                                                  mask=out_boundary)
            single_band = bands[0, ...]

            # compute median value for polygons
            intensity_center = np.nanmedian(single_band[watermask == 1])
            intensity_adjacent_area = single_band[(watermask == 0) &
                                                  (mask_buffer == 1)]

            intensity_adjacent_low = np.nanpercentile(intensity_adjacent_area,
                                                      15)

            # If polygon is brighter than adjancet pixels
            # the polygon does not belong to the dark land.
            # we don't compute bimodality
            if intensity_center > intensity_adjacent_low:
                bimodality_array_i = False
            else:
                intensity_array = single_band[mask_buffer]
                int_mask = (np.isnan(intensity_array)) | \
                           (intensity_array == 0)
                intensity_array = intensity_array[np.invert(int_mask)]
                # BimodalityMetrics requires at least 4 pixels
                if len(intensity_array) > 4:
                    metric_obj = BimodalityMetrics(intensity_array)
                    bimodality_array_i = metric_obj.compute_metric(
                        thresholds=thresholds)
                    if bimodality_array_i is False and extend_enabled:
                        bimodality_array_i = metric_obj.compute_metric_extended(
                                use_gmm=True,
                                use_kde=True,
                                gmm_params=dict(min_n=40, bic_thresh=-10.0, d_thresh=1.8, min_weight=0.12),
                                kde_params=dict(valley_depth_thresh=0.2, bootstrap=100, bootstrap_frac_thresh=0.6)
                            )

                    if debug_mode:
                        metric_output_i = metric_obj.get_metric()
                else:
                    # if intensity array is empty
                    bimodality_array_i = False
        else:
            # if the water body candiates covers the water,
            # we don't compute bimodality
            bimodality_array_i = True
    else:
        # if the water body candiates are too small,
        # we compare the ref_land_portion, which is binary image of the land.
        # If target area is only land, the area is deleted.
        bimodality_array_i = ref_land_portion != 1

    return i, bimodality_array_i, ref_land_portion, metric_output_i


def process_bright_water_component(args):
    """
    Process a bright water component and estimate bimodality metrics.
    This function takes a set of input arguments and processes a bright
    water component using various raster datasets such as landcover,
    intensity bands, and labeled water elements. It estimates bimodality
    metrics for the component based on certain conditions and thresholds.

    Parameters
    ----------
    args : tuple
    A tuple containing the following elements:
        - ind_bright_water: int
            The index of the bright water component.
        - sizes: int
            The size of the bright water component in pixels.
        - bounds: tuple
            The bounding box of the component
            (row, col, width, height).
        - output_water_block: np.ndarray
            numpy array of the labeled water elements raster dataset.
        - landcover_block: np.ndarray
            numpy array of the landcover raster dataset.
        - bands_block: np.ndarray
            numpy array of the intensity bands raster dataset.
        - ref_land_block: np.ndarray
            numpy array to the raster dataset representing land areas.
        - pol_ind: int
            Index of the polarization band to process.
        - threshold: tuple
            A tuple containing two threshold values for Bt
            and Ad metrics.
        - startline: int
            start line of the block
        - blocksize: int
            block size of the data

    Returns
    -------
    tuple
        A tuple containing the following results
        for the bright water component
            - Btmax (float): The estimated Bt metric value.
            - ADmax (float): The estimated AD metric value.
            - ind_bright_water (int): The index of the bright water component.
    """
    (ind_bright_water, sizes, bounds, output_water_block,
     landcover_block, bands_block, ref_land_block, pol_ind,
     threshold, startline, blocksize) = args

    # bounding box covering the bright waters
    bounds[3] = min(bounds[3], blocksize + startline)
    bounds[2] = max(bounds[2], startline)

    width = bounds[1] - bounds[0]
    height = bounds[3] - bounds[2]

    if bands_block.ndim == 2:
        bands_block = np.expand_dims(bands_block, axis=0)

    # Assume that blocks in block processing are split along
    # the y-axis only.
    slice_x = slice(bounds[0], bounds[0] + width)
    slice_y = slice(bounds[2] - startline, bounds[2] - startline + height)

    bands = bands_block[pol_ind, slice_y, slice_x]
    ref_land = ref_land_block[slice_y, slice_x]
    landcover = landcover_block[slice_y, slice_x]
    output_water = output_water_block[slice_y, slice_x]

    # Find areas where is within entire image boundary and
    # water areas (output_water == 0)
    adjacent_areas = (np.isnan(np.sum(bands, axis=0)) == 0) & \
                     (output_water == 0)
    # Fine water areas from ref_land and landcover
    landcover_water = (ref_land == 0) | (landcover == 0)

    mask_water = output_water == ind_bright_water + 1

    landcover_water_target = landcover_water[mask_water]
    landcover_portion = np.mean(landcover_water_target) \
        if landcover_water_target.size > 0 else 0

    # Initially, value is set to be higher than threshold
    ad_value = threshold[1] + 0.5
    bt_value = threshold[0] + 0.5

    # if most areas are covered by water in landcover map,
    # compute bimodality
    if landcover_portion > 0.99:
        margin = int((np.sqrt(2) - 1.2) * np.sqrt(sizes))
        margin = max(margin, 5)
        mask_buffer = ndimage.binary_dilation(
                        mask_water,
                        iterations=margin,
                        mask=adjacent_areas)

        intensity_array = bands[mask_buffer]
        bt_value, ad_value = estimate_bimodality(
            10 * np.log10(intensity_array))

    return bt_value, ad_value, ind_bright_water


def remove_false_water_bimodality_parallel(water_mask_path,
                                           pol_list,
                                           thresholds,
                                           outputdir,
                                           meta_info=None,
                                           input_dict=None,
                                           minimum_pixel=4,
                                           debug_mode=False,
                                           number_workers=1,
                                           lines_per_block=500):
    """
    Remove falsely detected water bimodality from an image in parallel.
    This function identifies and processes areas of water and adjacent lands
    to verify and refine the accuracy of water detection in an image.
    This function should be used only for ['VV', 'VH', 'HH', 'HV'].
    In the case that the other polarization is given, then return input
    as it is.

    Parameters
    ----------
    water_mask_path: str
        Path of binary mask file indicating water areas in the image.
    pol_list: list
        List of polarizations (e.g., ['VV', 'VH', 'HH', 'HV']).
    thresholds : list
        A list containing threshold values
        for different metrics. # ashman, bhc, surface_ratio, bm
    outputdir: str
        Directory where the output images and metrics are saved.
    meta_info: dict
        Contains metadata of the input image such as
        'geotransform' and 'projection'.
    input_dict: dict
        Additional inputs required for processing.
        Must contain keys like 'ref_land',
        'landcover', 'intensity', etc. if provided.
    minimum_pixel: int (default=4)
        Minimum number of pixels for a water body
        to be considered for processing.
    debug_mode: bool
        If True, additional output metrics and
        images are saved for debugging purposes.
    lines_per_block: int
        lines of the block processing

    Returns
    -------
    bimodality_total: numpy.ndarray
        An image indicating the bimodality values across the entire scene.
    """
    rows, cols = meta_info['length'], meta_info['width']

    input_lines_per_block = lines_per_block
    pol_str = "_".join(pol_list)

    # To minimize memory usage, the bimodality test will be
    # carried out with the block first, and entire image will be
    # used for the remained componenets.
    lines_per_block_set = [input_lines_per_block,
                           input_lines_per_block*3,
                           input_lines_per_block*20,
                           rows]
    # delete last iteration if rows is equal to 20 * input_lines_per_block
    lines_per_block_set = list(dict.fromkeys(
        [x for x in lines_per_block_set if x <= rows]))

    data_shape = [rows, cols]
    pad_shape = (0, 0)

    remove_false_path_prefix = 'remove_false_water_temp'
    remove_false_water_path_set = []

    for block_iter, lines_per_block in enumerate(lines_per_block_set):
        is_final_pass = (block_iter == len(lines_per_block_set) - 1) or \
            (lines_per_block == rows)
        block_params = _dswx_sar_util.block_param_generator(
            lines_per_block,
            data_shape,
            pad_shape)
        removed_false_water_path = os.path.join(
            outputdir,
            f'{remove_false_path_prefix}_{pol_str}_{block_iter}.tif')
        remove_false_water_path_set.append(removed_false_water_path)

        for block_ind, block_param in enumerate(block_params):

            logger.info(
                'remove_false_water_bimodality_parallel '
                f'{block_iter} block #{block_ind} from '
                f'{block_param.read_start_line} to '
                f'{block_param.read_start_line + block_param.read_length}')

            water_mask = _dswx_sar_util.get_raster_block(
                water_mask_path, block_param)

            # computes the connected components labeled image of boolean image
            # and also produces a statistics output for each label
            nb_components_water, output_water, stats_water, _ = (
                label_water_with_narrow_connections_split(
                    water_mask,
                    opening_size=3,
                )
            )
            nb_components_water = nb_components_water - 1
            logger.info(f'detected component number : {nb_components_water}')

            # The label raster is not read again; save it only for debugging.
            if debug_mode:
                water_label_str = os.path.join(
                    outputdir,
                    f'false_water_label_{pol_str}_{block_iter}.tif')
                _dswx_sar_util.write_raster_block(
                    water_label_str,
                    output_water,
                    block_param,
                    geotransform=meta_info['geotransform'],
                    projection=meta_info['projection'],
                    datatype='int32',
                    cog_flag=True,
                    scratch_dir=outputdir)

            intensity_block = _dswx_sar_util.get_raster_block(
                input_dict['intensity'], block_param)

            refland_block = _dswx_sar_util.get_raster_block(
                input_dict['ref_land'], block_param)

            bimodality_set = []

            # sizes are last column and
            # bounding boxes are first to forth column.
            sizes = stats_water[1:, -1]
            bounding_boxes = stats_water[1:, :4]
            index_set = []
            component_data = {}
            block_rows, block_cols = water_mask.shape
            for ind in range(0, nb_components_water):
                bbox_x, bbox_y, bbox_w, bbox_h = bounding_boxes[ind, :]
                size = sizes[ind]

                touches_boundary = (
                    bbox_y == 0 or
                    (bbox_y + bbox_h) >= block_rows
                )
                # Check if the component touches the boundary
                if (not is_final_pass) and touches_boundary:
                    continue

                margin = max(int((np.sqrt(2) - 1.2) * np.sqrt(size)), 1)

                sub_x_start = bbox_x - margin
                sub_x_end = bbox_x + bbox_w + margin
                sub_y_start = bbox_y - margin + block_param.read_start_line
                sub_y_end = bbox_y + bbox_h + margin + \
                    block_param.read_start_line

                # Adjust the bounds to be within the valid range
                sub_x_start = np.maximum(sub_x_start, 0)
                sub_y_start = np.maximum(sub_y_start, 0)
                sub_x_end = np.minimum(sub_x_end, cols)
                sub_y_end = np.minimum(sub_y_end, rows)
                index_set.append(ind)
                component_data[ind] = (
                    ind, size,
                    [sub_x_start, sub_x_end,
                    sub_y_start, sub_y_end])

            for pol_ind, pol in enumerate(pol_list):
                if pol in ['VV', 'VH', 'HH', 'HV']:
                    logger.info('removing false water using bimodality '
                                f'for {pol}')
                    # 1 dimensional array for bimodality values
                    bimodality_output = np.zeros(nb_components_water,
                                                 dtype='byte')
                    check_output = np.ones(len(sizes), dtype='byte')

                    if debug_mode:
                        metric_output = np.zeros([nb_components_water, 5])
                        ref_land_portion_output = \
                            np.zeros(nb_components_water)
                    extend_enabled = True
                    # Pass only each component's window, not the whole
                    # block: the job sees the same pixels, and joblib does
                    # not have to send (or hash) the full block per job.
                    args_list = []
                    for i in component_data.keys():
                        win_rows, win_cols, local_bounds = _component_window(
                            component_data[i][2],
                            block_param.read_start_line,
                            block_param.block_length)
                        args_list.append((
                            component_data[i][0],
                            component_data[i][1],
                            local_bounds,
                            refland_block[win_rows, win_cols],
                            0,
                            _component_bands(
                                intensity_block, pol_ind, win_rows, win_cols),
                            output_water[win_rows, win_cols],
                            thresholds,
                            minimum_pixel,
                            debug_mode,
                            extend_enabled,
                            0,
                            local_bounds[3]))
                    with Parallel(n_jobs=number_workers) as parallel:
                        results = parallel(
                            delayed(process_dark_land_component)(args)
                            for args in args_list)

                    # Assign results computed in parallel into variables
                    for result in results:
                        bimodal_ind, bimodality_array_i, \
                            ref_land_portion_output_i, metric_output_i = result
                        bimodality_output[bimodal_ind] = bimodality_array_i
                        check_output[bimodal_ind] = 0
                        if debug_mode:
                            ref_land_portion_output[bimodal_ind] = \
                                ref_land_portion_output_i
                            metric_output[bimodal_ind, :] = metric_output_i
                    if nb_components_water > 65535:
                        output_water_type = 'uint32'
                    else:
                        output_water_type = 'uint16'
                    output_water = output_water.astype(output_water_type)
                    old_val = np.arange(1, nb_components_water + 1) - .1
                    index_array_to_image = np.searchsorted(
                        old_val, output_water).astype(dtype=output_water_type)
                    bimodality_output_add = np.insert(bimodality_output, 0, 0,
                                                      axis=0)
                    bimodality_image = bimodality_output_add[
                        index_array_to_image].astype('byte')
                    del bimodality_output

                    # Skip saving the checking file in last iteration
                    if block_iter < len(lines_per_block_set)-1:
                        check_output = np.insert(check_output, 0, 0, axis=0)
                        check_image = check_output[
                            index_array_to_image].astype('byte')

                    bimodality_set.append(bimodality_image)

                    if debug_mode:
                        ref_land_portion_output = np.insert(
                            ref_land_portion_output, 0, -1, axis=0)
                        ref_land_portion_image = ref_land_portion_output[
                            index_array_to_image]
                        _dswx_sar_util.write_raster_block(
                            os.path.join(
                                outputdir,
                                f'land_portion_{pol}_{block_iter}.tif'),
                            ref_land_portion_image,
                            block_param,
                            geotransform=meta_info['geotransform'],
                            projection=meta_info['projection'],
                            datatype='float32',
                            cog_flag=True,
                            scratch_dir=outputdir)

                        metric_detail_name = [
                            f'binary_ahman_{pol}_{block_iter}.tif',
                            f'binary_bhc_{pol}_{block_iter}.tif',
                            f'binary_asurface_ratio_{pol}_{block_iter}.tif',
                            f'binary_bm_coeff_{pol}_{block_iter}.tif',
                            f'binary_bc_coeff_{pol}_{block_iter}.tif']

                        metric_output = np.insert(metric_output,
                                                  0,
                                                  np.zeros([1, 5]),
                                                  axis=0)
                        for metric_ind, metric_name in enumerate(
                             metric_detail_name):

                            metric_image0 = metric_output[index_array_to_image,
                                                          metric_ind]
                            _dswx_sar_util.write_raster_block(
                                os.path.join(outputdir, metric_name),
                                metric_image0,
                                block_param,
                                geotransform=meta_info['geotransform'],
                                projection=meta_info['projection'],
                                datatype='float32',
                                cog_flag=True,
                                scratch_dir=outputdir)
                    del results, bimodality_output_add
                    del bimodality_image, check_output
                    gc.collect()

            if {'HH', 'HV', 'VV', 'VH'}.intersection(set(pol_list)):
                bimodality_total = np.array(
                    np.nansum(bimodality_set, axis=0) > 0,
                    dtype='byte')
                # 0 value in output_water indicates the non-water
                bimodality_total[output_water == 0] = False
            else:
                # If the polarization is not in the list
                # ['VV', 'VH', 'HH', 'HV'],
                # Return input as it is without further modification.
                bimodality_total = water_mask
            del output_water, bimodality_set

            _dswx_sar_util.write_raster_block(
                removed_false_water_path,
                bimodality_total,
                block_param,
                geotransform=meta_info['geotransform'],
                projection=meta_info['projection'],
                datatype='byte',
                cog_flag=True,
                scratch_dir=outputdir)

            # Skip saving the checking file in last iteration
            if block_iter < len(lines_per_block_set) - 1:
                # 'check_remove_false_water' has 1 value
                # for unprocessed components
                # due to its touching the boundaries and
                # has 0 value for processed components.
                check_remove_false_water_path = os.path.join(
                    outputdir,
                    f'check_remove_false_water_{pol_str}_{block_iter}.tif')
                _dswx_sar_util.write_raster_block(
                    check_remove_false_water_path,
                    check_image,
                    block_param,
                    geotransform=meta_info['geotransform'],
                    projection=meta_info['projection'],
                    datatype='byte',
                    cog_flag=True,
                    scratch_dir=outputdir)
                # In last block, the input water change to entire image.
                # When dealing with the entire image, only remaining components
                # will be checked.
                if block_param.block_length + \
                   block_param.read_start_line >= rows:

                    water_mask_path = check_remove_false_water_path
                del check_image
            del bimodality_total
            gc.collect()

    if len(remove_false_water_path_set) >= 2:
        # Merge two results processed with block and entire image
        merged_removed_false_water_path = os.path.join(
            outputdir, f'merged_removed_false_water_{pol_str}.tif'
        )
        _dswx_sar_util.merge_binary_layers(
            layer_list=remove_false_water_path_set,
            value_list=[1] * len(lines_per_block_set),
            merged_layer_path=merged_removed_false_water_path,
            lines_per_block=input_lines_per_block,
            mode='or',
            cog_flag=True,
            scratch_dir=outputdir)
    else:
        merged_removed_false_water_path = remove_false_water_path_set[0]

    return merged_removed_false_water_path


def fill_gap_water_bimodality_parallel(
        bright_water_path,
        pol_list,
        threshold=None,
        meta_info=None,
        outputdir=None,
        input_dict=None,
        number_workers=1,
        lines_per_block=500,
        debug_mode=False):
    """Fill gaps in water bodies using bimodality and
    normalized separation metrics in parallel.

    This function fills gaps in water bodies using bimodality and
    normalized separation metrics in parallel. It estimates bimodality
    and normalized separation for bright water components,
    and combines the metrics to create a binary image indicating water gaps.

    Parameters
    ----------
    bright_water_path : str
        Path indicating the binary water mask as a 2D NumPy array.
    pol_list : list
        List of polarization bands.
    threshold : list
        A list containing two threshold values for Bt and Ad metrics.
    meta_info : dict
        Metadata information such as geotransform and projection.
    outputdir : str
        Directory path for saving intermediate raster outputs.
    input_dict : dict
        A dictionary containing file paths for landcover, intensity bands,
        binary water mask, and raster dataset representing land areas.
    lines_per_block: int
        Number of lines to be used for the block processing

    Returns
    -------
    bimodal_ad_binary : numpy.ndarray
        A binary 2D NumPy array indicating the water gaps.
    """
    if threshold is None:
        threshold = [0.7, 1.5]

    rows, cols = meta_info['length'], meta_info['width']
    input_lines_per_block = lines_per_block
    pol_str = "_".join(pol_list)

    # To minimize memory usage, the bimodality test will be
    # carried out with the block first, and entire image will be
    # used for the remained componenets.
    lines_per_block_set = [lines_per_block,
                           lines_per_block * 20,
                           rows]
    data_shape = [rows, cols]
    pad_shape = (0, 0)

    fill_gap_path_prefix = 'fill_gap_water_temp'
    remove_bright_water_path_set = []

    for block_iter, lines_per_block in enumerate(lines_per_block_set):

        block_params = _dswx_sar_util.block_param_generator(
            lines_per_block,
            data_shape,
            pad_shape)
        removed_bright_water_path = os.path.join(
            outputdir,
            f'{fill_gap_path_prefix}_{pol_str}_{block_iter}.tif')

        remove_bright_water_path_set.append(removed_bright_water_path)

        for block_ind, block_param in enumerate(block_params):
            logger.info(
                f'fill_gap_water_bimodality_parallel block #{block_ind} '
                f'from {block_param.read_start_line} to '
                f'{block_param.read_start_line + block_param.read_length}')
            water_mask = _dswx_sar_util.get_raster_block(
                bright_water_path, block_param)
            out_boundary = _dswx_sar_util.get_raster_block(
                input_dict['no_data'], block_param)
            water_mask[out_boundary == 1] = 0
            intensity_block = _dswx_sar_util.get_raster_block(
                input_dict['intensity'], block_param)
            landcover_block = _dswx_sar_util.get_raster_block(
                input_dict['landcover'], block_param)
            refland_block = _dswx_sar_util.get_raster_block(
                input_dict['ref_land'], block_param)

            # computes the connected components labeled image of boolean image
            # and also produces a statistics output for each label
            nb_components_water, output_water, stats_water, _ = \
                cv2.connectedComponentsWithStats(water_mask.astype(np.uint8),
                                                 connectivity=8)
            if nb_components_water > 65535:
                output_water_type = 'uint32'
            else:
                output_water_type = 'uint16'
            del out_boundary, water_mask

            nb_components_water = nb_components_water - 1
            logger.info(f'detected component number : {nb_components_water}')

            # The label raster is not read again; save it only for debugging.
            if debug_mode:
                water_label_str = os.path.join(
                    outputdir, f'water_label_bright_water_{pol_str}.tif')
                _dswx_sar_util.write_raster_block(
                    water_label_str,
                    output_water,
                    block_param,
                    geotransform=meta_info['geotransform'],
                    projection=meta_info['projection'],
                    datatype='int32',
                    cog_flag=True,
                    scratch_dir=outputdir)

            bimodality_set = np.zeros([block_param.block_length, cols],
                                      dtype='byte')

            sizes = stats_water[1:, -1]
            bounding_boxes = stats_water[1:, :4]
            index_set = []
            component_data = {}
            for ind in range(0, nb_components_water):
                bbox_x, bbox_y, bbox_w, bbox_h = bounding_boxes[ind, :]

                # Check if the component touches the boundary
                if bbox_y != 0 and \
                   (bbox_y + bbox_h) != block_param.block_length:

                    margin = int((np.sqrt(2) - 1.2) * np.sqrt(sizes[ind]))
                    sub_x_start = bbox_x - margin
                    sub_x_end = bbox_x + bbox_w + margin + 1
                    sub_y_start = bbox_y - margin + block_param.read_start_line
                    sub_y_end = bbox_y + bbox_h + \
                        margin + 1 + block_param.read_start_line

                    # Adjust the bounds to be within the valid range
                    sub_x_start = np.maximum(sub_x_start, 0)
                    sub_y_start = np.maximum(sub_y_start, 0)
                    sub_x_end = np.minimum(sub_x_end, cols)
                    sub_y_end = np.minimum(sub_y_end, rows)

                    size = sizes[ind]
                    index_set.append(ind)
                    component_data[ind] = (ind,
                                           size,
                                           [sub_x_start,
                                            sub_x_end,
                                            sub_y_start,
                                            sub_y_end])

            for pol_ind, pol in enumerate(pol_list):
                if pol in ['VV', 'VH', 'HH', 'HV']:
                    logger.info(
                        'filling bright water bodies with bimodality '
                        f'using {pol}')
                    bimodality_output = np.zeros(len(sizes),
                                                 dtype='byte')
                    check_output = np.ones(len(sizes),
                                           dtype='byte')

                    # Pass only each component's window (see
                    # remove_false_water_bimodality_parallel).
                    args_list = []
                    for i in component_data.keys():
                        win_rows, win_cols, local_bounds = _component_window(
                            component_data[i][2],
                            block_param.read_start_line,
                            block_param.block_length)
                        args_list.append((
                            component_data[i][0],
                            component_data[i][1],
                            local_bounds,
                            output_water[win_rows, win_cols],
                            landcover_block[win_rows, win_cols],
                            _component_bands(
                                intensity_block, pol_ind, win_rows, win_cols),
                            refland_block[win_rows, win_cols],
                            0,
                            threshold,
                            0,
                            local_bounds[3]))

                with Parallel(n_jobs=number_workers) as parallel:
                    results = parallel(
                        delayed(process_bright_water_component)(args)
                        for args in args_list)

                for res in results:
                    bt_value, ad_value, result_ind = res
                    bimodality_bright_water = \
                        (bt_value < threshold[0]) | \
                        (ad_value < threshold[1])
                    bimodality_output[result_ind] = bimodality_bright_water

                    # To avoid the duplicated jobs,
                    # the checked compoenents is recorded.
                    check_output[result_ind] = 0

                output_water = output_water.astype(output_water_type)

                old_val = np.arange(1, nb_components_water + 1) - .1
                index_array_to_image = np.searchsorted(
                    old_val, output_water).astype(output_water_type)
                bimodality_output = np.insert(bimodality_output, 0, 0, axis=0)
                check_output = np.insert(check_output, 0, 0, axis=0)

                bimodality_image = bimodality_output[
                    index_array_to_image].astype(dtype='byte')
                check_image = check_output[
                    index_array_to_image].astype(dtype='byte')
                bimodality_set += bimodality_image

            bimodal_ad_binary = bimodality_set > 0
            # 0 value in output_water indicates the non-water
            bimodal_ad_binary[output_water == 0] = False
            del bimodality_set
            gc.collect()
            _dswx_sar_util.write_raster_block(
                removed_bright_water_path,
                bimodal_ad_binary,
                block_param,
                geotransform=meta_info['geotransform'],
                projection=meta_info['projection'],
                datatype='byte',
                cog_flag=True,
                scratch_dir=outputdir)

            check_fill_gap_path = os.path.join(
                outputdir, f'check_fill_gap_{pol_str}_{block_iter}.tif')

            _dswx_sar_util.write_raster_block(
                check_fill_gap_path,
                check_image,
                block_param,
                geotransform=meta_info['geotransform'],
                projection=meta_info['projection'],
                datatype='byte',
                cog_flag=True,
                scratch_dir=outputdir)

        # In last block, the input water change to entire image.
        # When dealing with the entire image, only remaining components
        # will be checked.
        if block_param.block_length + block_param.read_start_line >= rows:
            bright_water_path = check_fill_gap_path

    # Merge two results processed with block and entire image
    meregd_fill_gap_layer_path = os.path.join(
        outputdir, f'merged_fill_gap_{pol_str}.tif'
    )
    _dswx_sar_util.merge_binary_layers(
        layer_list=remove_bright_water_path_set,
        value_list=[1] * len(lines_per_block_set),
        merged_layer_path=meregd_fill_gap_layer_path,
        lines_per_block=input_lines_per_block,
        mode='or',
        cog_flag=True,
        scratch_dir=outputdir)

    return meregd_fill_gap_layer_path


def write_ref_land_from_landcover_and_wbd_streaming(
    landcover_path: str,
    wbd_path: str,
    out_path: str,
    geotransform,
    projection,
    landcover_label: dict,
    wbd_threshold: float = 50.0,   # <-- choose as you want (0..100)
    block_x: int = 2048,
    block_y: int = 2048,
):
    """
    Build ref_land mask (0/1 byte) in a streaming way:

      landcover_not_water =
          if 'openSea' in label:
              lc != openSea AND lc != PermanentWaterBodies
          else:
              lc != PermanentWaterBodies AND lc != No_data

      ref_land = landcover_not_water AND (wbd < wbd_threshold)

    Assumptions:
      - landcover is integer-coded
      - wbd is 0..100 (float or int)
    """
    lc_ds = gdal.Open(landcover_path, gdal.GA_ReadOnly)
    if lc_ds is None:
        raise RuntimeError(f"Failed to open {landcover_path}")
    lc_band = lc_ds.GetRasterBand(1)
    xsize, ysize = lc_ds.RasterXSize, lc_ds.RasterYSize

    wbd_ds = gdal.Open(wbd_path, gdal.GA_ReadOnly)
    if wbd_ds is None:
        raise RuntimeError(f"Failed to open {wbd_path}")
    wbd_band = wbd_ds.GetRasterBand(1)

    if wbd_ds.RasterXSize != xsize or wbd_ds.RasterYSize != ysize:
        raise ValueError("landcover and wbd size mismatch")

    # labels
    perm_water = landcover_label.get("Permanent water bodies", None)
    open_sea   = landcover_label.get("openSea", None)
    nodata_lc  = landcover_label.get("No_data", None)

    if perm_water is None:
        raise ValueError("landcover_label missing 'Permanent water bodies' key")

    out_ds, out_band = create_gtiff_1band(
        out_path, xsize, ysize, gdal.GDT_Byte,
        geotransform, projection, nodata=0, nbits=8,
        blockx=512, blocky=512
    )

    for xoff, yoff, xwin, ywin in iter_windows(xsize, ysize, block_x, block_y):
        lc = lc_band.ReadAsArray(xoff, yoff, xwin, ywin)
        wbd = wbd_band.ReadAsArray(xoff, yoff, xwin, ywin)
        if lc is None or wbd is None:
            raise RuntimeError("ReadAsArray returned None")

        # landcover_not_water (streaming)
        if open_sea is not None:
            landcover_not_water = (lc != open_sea) & (lc != perm_water)
        else:
            # original logic: perm water and No_data are treated as "water/invalid"
            if nodata_lc is None:
                landcover_not_water = (lc != perm_water)
            else:
                landcover_not_water = (lc != perm_water) & (lc != nodata_lc)

        # wbd threshold (0..100): keep land only where wbd is LOW
        # (cast wbd to float32 safely w/o copy if already float)
        wbd_f = wbd.astype(np.float32, copy=False)
        wbd_not_water = (wbd_f < float(wbd_threshold))

        ref_land = (landcover_not_water & wbd_not_water).astype(np.uint8, copy=False)
        out_band.WriteArray(ref_land, xoff, yoff)

    out_band.FlushCache()
    out_ds.FlushCache()

    out_band = None
    out_ds = None
    lc_band = None
    lc_ds = None
    wbd_band = None
    wbd_ds = None
