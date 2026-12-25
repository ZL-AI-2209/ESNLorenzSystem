import numpy as np
from tqdm import tqdm
from sklearn.linear_model import RidgeCV
from scipy import sparse
from scipy.sparse.linalg import eigs
import logging
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import wasserstein_distance
from scipy.signal import welch

logging.basicConfig(
    level=logging.WARNING,
    datefmt="%Y-%m-%d %H:%M:%S",
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", 
    handlers=[
        logging.FileHandler("model/app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ]
)

logger = logging.getLogger(__name__)


class EchoStateNetworks:
    def __init__(self, alpha, spectral_radius, reservoir_size, params):
        self.reservoir_size = reservoir_size
        self.spectral_radius = spectral_radius
        
        self.number_generation_weigth = params.number_generation_weigth
        self.alpha = alpha
        self.input_dim = params.input_data
        
        self.number_samples = params.numberSamplesTest
        
        self.timestep = params.timestep
        self.tau = params.takens_offset
        self.lag_offset = int (round (self.tau / self.timestep))
        self.n_lags = params.number_lags
        
        self.warmup_len = int (params.timeWarmup / params.timestep)
        self.l_predict = int (params.timePredict / params.timestep)
        self.number_samples_best = params.number_samples_best
        self.number_samples_worst = params.number_samples_worst
    
        self.rng = np.random.default_rng()
        self.W_in = self.rng.uniform(-0.3, 0.3, size=(self.reservoir_size, self.input_dim)) 
        self.W_res = None
        self.W_out = None
        self.hidden_state = np.zeros(self.reservoir_size)
        self.predict = None

    def _reservoir_states(self, input_data):

        self.hidden_state = (1 - self.alpha) * self.hidden_state + self.alpha * np.tanh(
            self.W_res.dot(self.hidden_state) + self.W_in.dot(input_data)
        )

    def _init_W_res(self):
        deg = min(8, self.reservoir_size - 1)
        rows = np.repeat(np.arange(self.reservoir_size), deg)
        cols = np.concatenate([
            (self.rng.choice(self.reservoir_size - 1, size=deg, replace=False) + i + 1) % self.reservoir_size
            for i in range(self.reservoir_size)
        ])

        weights = self.rng.uniform(-0.5, 0.5, size=self.reservoir_size * deg)

        self.W_res = sparse.csr_matrix(
            (weights, (rows, cols)), 
            shape=(self.reservoir_size, self.reservoir_size),
            dtype=np.float64
        )

        k_eig = min(6, self.reservoir_size - 2)
        eigenvalues = eigs(self.W_res, k=k_eig, which='LM', return_eigenvectors=False)
        max_eig = np.max(np.abs(eigenvalues))
        
        self.W_res = self.W_res * (self.spectral_radius / max_eig)
        
    def _harvesting_states(self, harvesting_data):
        self.hidden_state = np.zeros(self.reservoir_size)
        for t_data in harvesting_data:
            self._reservoir_states(t_data)
            
    def _lags_generate (self, data, t):

        number = self.n_lags + 1
        lags = np.zeros (number)
        
        for i in range (number):
            lags[i] = data[t - i*self.lag_offset]
            
        return lags

    def train(self, data):
        self._init_W_res()
        
        data = sliding_window_view (data, window_shape = self.n_lags * self.lag_offset + 1)[:, ::self.lag_offset][:, ::-1]
        
        harvesting_data = data[:self.warmup_len, :]
        train_data = data[self.warmup_len:, :]
        len_train = len(train_data)
        
        X_train_scaled = np.zeros((len_train, self.reservoir_size))
        
        self._harvesting_states(harvesting_data)
        
        for t, t_data in enumerate(tqdm(train_data, desc="Training")):
            X_train_scaled[t, :] = self.hidden_state
            self._reservoir_states(t_data)

        alphas = np.logspace(-3, 3, 100) 
        ridge_cv = RidgeCV(alphas=alphas, cv=None)  
        ridge_cv.fit(X_train_scaled, train_data[:, 0])
        
        self.W_out = ridge_cv.coef_
        
    def _calculation_metrics (self, x_true, x_pred, 
                             short_horizon = 200, 
                             threshold_vtp = 0.4):
        
        std_true = np.std (x_true)
        
        mse_short = np.mean((x_true[:short_horizon] - x_pred[:short_horizon]) ** 2)
        nrmse_short = np.sqrt(mse_short) / std_true
        
        wass_dist = wasserstein_distance (x_true, x_pred) / std_true 
        
        error_timestep = np.abs(x_true - x_pred) / std_true
                    
        vtp = np.argmax (error_timestep > threshold_vtp) * self.timestep
        
            
        return {
            "nrmse_short": nrmse_short,
            "wass_dist": wass_dist,
            "vtp": vtp
        }
    
    def _calculate_PSD (self, x_true, x_pred,           
                                 eps = 1e-12, 
                                 f_max = 5.0, 
                                 nperseg=4096, 
                                 fs=100.0):
        
        freqs, psd_true = welch(x_true, fs=fs, window='hann', nperseg=nperseg, detrend='constant')
        _, psd_pred = welch(x_pred, fs=fs, window='hann', nperseg=nperseg, detrend='constant')
    
        mask = (freqs > 0) & (freqs <= f_max)
        f_band = freqs[mask]
        p_true = psd_true[mask]
        p_pred = psd_pred[mask]
        
        psd_log_error = np.sqrt(np.mean((np.log10(p_true + eps) - np.log10(p_pred + eps)) ** 2))
        psd_l2_error = np.linalg.norm(p_true - p_pred) / np.linalg.norm(p_true)
        
        return {
            "psd_log_error": psd_log_error,
            "psd_l2_error": psd_l2_error,
            "p_true": p_true,
            "p_pred": p_pred
        }
    
    def _calculation_global_metrics (self, g_NRMSE, g_wDist, g_PSD, w_MSE = 1.5, w_dist = 0.66, w_PSD = 2.99):
        
        return 0.4 * g_NRMSE / (g_NRMSE + w_MSE) + 0.35 * g_wDist / (g_wDist + w_dist) + 0.25 * g_PSD / (g_PSD + w_PSD)
                          
    def training_and_evaluate(self, data_samples, data_train):
        n = self.number_samples
        w = self.number_generation_weigth
        L = self.n_lags * self.lag_offset
        horizon_start = self.warmup_len + L

        VPT_samples = np.zeros((w, n))
        NRMSE_samples = np.zeros((w, n))
        wass_dist_samples = np.zeros((w, n))
        PSD_log_samples = np.zeros((w, n))
        PSD_l2_samples = np.zeros((w, n))
        self.predict = np.zeros((w, n, self.l_predict))

        for number_generation in range(w):

            self.train(data_train)

            for i, sample in enumerate(tqdm(data_samples[:self.number_samples], desc=f"Evaluating (Gen {number_generation + 1}/{w})")):
                harvesting = sample[:horizon_start]
                harvesting = sliding_window_view(harvesting, window_shape=L + 1)[:, ::self.lag_offset][:, ::-1]
                self._harvesting_states(harvesting)

                original_data = sample[horizon_start:]
                sample_lags = sample[self.warmup_len:].copy()

                for t in range(L, L + self.l_predict):
                    sample_lags[t] = self.W_out.dot(self.hidden_state)
                    self._reservoir_states(self._lags_generate(data=sample_lags, t=t))

                predict = sample_lags[L:]
                m = self._calculation_metrics(original_data, predict)
                p = self._calculate_PSD(original_data, predict)

                NRMSE_samples[number_generation, i] = m["nrmse_short"]
                wass_dist_samples[number_generation, i] = m["wass_dist"]
                VPT_samples[number_generation, i] = m["vtp"]
                PSD_log_samples[number_generation, i] = p["psd_log_error"]
                PSD_l2_samples[number_generation, i] = p["psd_l2_error"]
                self.predict[number_generation, i] = predict

        warmup_expanded = np.broadcast_to(
            data_samples[:self.number_samples, :horizon_start], (w, n, horizon_start)
        )
        forecast_predict = np.concatenate([warmup_expanded, self.predict], axis=2)

        global_metric = self._calculation_global_metrics(
            NRMSE_samples, wass_dist_samples, PSD_log_samples
        )

        global_metric_ft = global_metric.ravel()
        predict_ft = forecast_predict.reshape(w * n, -1)
        wass_ft = wass_dist_samples.ravel()

        sorted_index = np.argsort(global_metric_ft)
        best_index = sorted_index[:self.number_samples_best]
        worst_index = sorted_index[-self.number_samples_worst:]
        index_samples = np.concatenate([best_index, worst_index])

        orig_sample_indices = index_samples % n

        predict_print = predict_ft[index_samples]
        series_print = data_samples[orig_sample_indices]
        metric_print = global_metric_ft[index_samples]

        NRMSE_mean = np.median(NRMSE_samples, axis=0)
        wass_mean = np.median(wass_dist_samples, axis=0)
        VPT_mean = np.median(VPT_samples, axis=0)
        PSD_log_mean = np.median(PSD_log_samples, axis=0)
        PSD_l2_mean = np.median(PSD_l2_samples, axis=0)

        PSD_res = self._calculate_PSD(
            series_print[0][horizon_start:],
            predict_print[0][horizon_start:]
        )

        full_print = {
            "pred_print": predict_print,
            "true_print": series_print,
            "metric": metric_print
        }

        best_print = {
            "pred_print": predict_print[0],
            "true_print": series_print[0],
            "metric_print": metric_print[0],
            "p_res": (PSD_res["p_true"], PSD_res["p_pred"]),
            "W1": wass_ft[index_samples[0]],
            "PSD_log": PSD_res["psd_log_error"]
        }

        full_metrics = {
            "global": np.mean (global_metric, axis = 0),
            "NRMSE": NRMSE_mean,
            "wasserstein_dist": wass_mean,
            "VPT": VPT_mean,
            "psd_log_error": PSD_log_mean,
            "psd_l2_error": PSD_l2_mean
        }

        return best_print, full_print, full_metrics