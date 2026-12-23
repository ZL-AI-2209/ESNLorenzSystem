import numpy as np
import optuna
import argparse
import sqlite3
import json
from pathlib import Path
from types import SimpleNamespace
import logging
from contextlib import closing
from EchoStateNetworks import EchoStateNetworks

import plot_res


Path("model").mkdir(parents=True, exist_ok=True)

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

parser = argparse.ArgumentParser(description="Generate Lorenz system data for machine learning.")
parser.add_argument('-f', '--params_path', help='Parameters file path', type=str, required=True)
parser.add_argument('-n', "--number_trials", help='Number of additional experiments', type=int, required=True)
args = parser.parse_args()


class Experiment:

    def __init__(self, params_path):
        params_path = Path(params_path)
        params = json.loads(
            params_path.read_text(encoding="utf-8"),
            object_hook=lambda d: SimpleNamespace(**d)
        )
        self.params = params

        self.plot_dir = Path(params.plot_dir)
        self.best_plot_dir = Path(params.best_plot_dir)
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.best_plot_dir.mkdir(parents=True, exist_ok=True)
        

        self.step = params.timestep
        self.warmup_len = int(round(params.timeWarmup / self.step))
        self.path_data = Path(params.pathSaveData)

        self.data_train = np.load(self.path_data / "ValidationData.npy")
        self.data_test = np.load(self.path_data / "TestData.npy")

        self.number_samples = params.numberSamples
        self.number_samples_best = params.number_samples_best
        self.number_samples_worst = params.number_samples_worst

        self.alpha_set = params.alpha_set
        self.spectral_radius_set = params.spectral_radius_set
        self.size_reservoir_set = params.size_reservoir_set

        self.best_alpha = 0.0
        self.best_spectral_radius = 0.0
        self.best_size_reservoir = 0
        self.id_exp = 0

        self.db_path = Path(params.db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.db_file = self.db_path / "experiment_results.db"
        self.db_url = f"sqlite:///{self.db_file.resolve()}"

        self.plot_best = None
        self.db_conn = None
        self.best_pred_series = None
        self.best_original_series = None

        self.global_metric = {}
        self.global_NRMSE = {}
        self.global_W_dist = {}
        self.global_VTP = {}

    def _create_db(self):
        try:
            conn = sqlite3.connect(str(self.db_file))
        except Exception:
            logger.exception("Configuration file or directory not found. Path = %s", self.db_path)
            raise

        cursor = conn.cursor()

        cursor.execute("""
                        CREATE TABLE IF NOT EXISTS full_metrics(
                            id_full_metrics INTEGER PRIMARY KEY,
                            trial_id INTEGER,
                            W_dist REAL NOT NULL,
                            NRMSE REAL NOT NULL,
                            VPT REAL NOT NULL,
                            PSD_log NOT NULL,
                            PSD_l2 NOT NULL,
                            FOREIGN KEY (trial_id) REFERENCES trials(trial_id) ON DELETE CASCADE
                        )
                        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiment_samples (
                id_exp_sample INTEGER PRIMARY KEY AUTOINCREMENT,
                trial_id INTEGER,
                id_sample INTEGER,
                global_metric REAL NOT NULL,
                W_dist REAL NOT NULL,
                NRMSE REAL NOT NULL,
                VPT REAL NOT NULL,
                PSD_log NOT NULL,
                PSD_l2 NOT NULL,
                FOREIGN KEY (trial_id) REFERENCES trials(trial_id) ON DELETE CASCADE
            )
        """)

        conn.commit()
        conn.close()

    def _save_best_params(self, s, n, a):
        self.best_spectral_radius = s
        self.best_size_reservoir = n
        self.best_alpha = a

    def save_experiment_samples(self, samples_data):
        with closing(sqlite3.connect(self.db_file, timeout=30)) as conn:
            with conn:
                conn.executemany(
                    "INSERT INTO experiment_samples (trial_id, id_sample, global_metric, W_dist, NRMSE, VPT, PSD_log, PSD_l2) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    samples_data
                )

    def save_metrics(self, trial_id, W_dist, NRMSE, VPT, PSD_log, PSD_l2):
        with closing(sqlite3.connect(self.db_file, timeout=30)) as conn:
            with conn:
                conn.execute(
                    """INSERT INTO full_metrics (trial_id, W_dist, NRMSE, VPT, PSD_log, PSD_l2) VALUES (?, ?, ?, ?, ?, ?)""",
                    (trial_id, W_dist, NRMSE, VPT, PSD_log, PSD_l2)
                )

    def objective(self, trial):
        a = trial.suggest_float("alpha", self.alpha_set[0], self.alpha_set[1], step=self.alpha_set[2])
        s = trial.suggest_float("spectral_radius", self.spectral_radius_set[0], self.spectral_radius_set[1], step=self.spectral_radius_set[2])
        n = trial.suggest_int("size_reservoir", self.size_reservoir_set[0], self.size_reservoir_set[1], step=self.size_reservoir_set[2])

        experiment_ESN = EchoStateNetworks(a, s, n, params=self.params)

        self.plot_best, plot_best_worst, metrics = experiment_ESN.training_and_evaluate(
            self.data_test, self.data_train
        )

        predictions = plot_best_worst["pred_print"]
        originals = plot_best_worst["true_print"]
        metric_print = plot_best_worst["metric"]

        global_metric = metrics["global"]
        NRMSE = metrics["NRMSE"]
        W_dist = metrics["wasserstein_dist"]
        VPT = metrics["VPT"]
        PSD_log = metrics["psd_log_error"]
        PSD_l2 = metrics["psd_l2_error"]

        self.best_pred_series = predictions[0]
        self.best_original_series = originals[0]

        mean_global_metric = np.mean(global_metric, axis=0) if global_metric.ndim == 2 else global_metric
        mean_NRMSE = np.mean(NRMSE, axis=0) if NRMSE.ndim == 2 else NRMSE
        mean_W_dist = np.mean(W_dist, axis=0) if W_dist.ndim == 2 else W_dist
        mean_VPT = np.mean(VPT, axis=0) if VPT.ndim == 2 else VPT
        mean_PSD_log = np.mean(PSD_log, axis=0) if PSD_log.ndim == 2 else PSD_log
        mean_PSD_l2 = np.mean(PSD_l2, axis=0) if PSD_l2.ndim == 2 else PSD_l2

        med_global = float(np.median(mean_global_metric))
        med_NRMSE = float(np.median(mean_NRMSE))
        med_W_dist = float(np.median(mean_W_dist))
        med_VPT = float(np.median(mean_VPT))
        med_PSD_log = float(np.median(mean_PSD_log))
        med_PSD_l2 = float(np.median(mean_PSD_l2))

        logger.warning(
            "Test value: Final global metric = %f, NRMSE = %f, W_dist = %f, VPT = %f, PSD_log = %f, PSD_l2 = %f",
            med_global, med_NRMSE, med_W_dist, med_VPT, med_PSD_log, med_PSD_l2
        )

        data_full_samples = np.column_stack((
            np.full(self.number_samples, trial.number),
            np.arange(self.number_samples),
            mean_global_metric,
            mean_W_dist,
            mean_NRMSE,
            mean_VPT,
            mean_PSD_log,
            mean_PSD_l2
        ))

        self.save_experiment_samples(data_full_samples)
        self.save_metrics(
            trial.number, med_W_dist, med_NRMSE, med_VPT, med_PSD_log, med_PSD_l2
        )

        plot_res.save_plot_experiment(
            prediction_series=predictions,
            original_series=originals,
            metric=metric_print,
            id_experiment=trial.number,
            plot_dir=self.plot_dir,
            number_samples_best=self.number_samples_best,
            number_samples_worst=self.number_samples_worst,
            warmup_len=self.warmup_len,
            step=self.step,
        )

        return float(0.7 * med_global + 0.3 * np.quantile(mean_global_metric, q=0.75))

    def callback(self, study, trial):
        logger.warning(
            f"Iteration = {trial.number}, metric = {trial.value:.4f}, "
            f"params: alpha = {trial.params['alpha']:.4f}, "
            f"spectral_radius = {trial.params['spectral_radius']:.4f}, "
            f"size_reservoir = {trial.params['size_reservoir']}"
        )

        if study.best_trial.number == trial.number:
            self.id_exp = trial.number
            self._save_best_params(
                trial.params['spectral_radius'],
                trial.params['size_reservoir'],
                trial.params['alpha']
            )
            if self.best_original_series is not None and len(self.best_original_series) > 0:
                plot_res.plot_new_best(
                    plot_best=self.plot_best,
                    best_plot_dir=self.best_plot_dir,
                    id_exp=self.id_exp,
                    warmup_len=self.warmup_len,
                    step=self.step,
                )
                logger.warning("A new best value has been found. The result has been saved.")

    def run_experiment(self, number_trials):
        study = optuna.create_study(
            direction="minimize",
            study_name="experiment_RC",
            storage=str(self.db_url),
            load_if_exists=True
        )

        self._create_db()

        study.optimize(
            self.objective,
            n_trials=number_trials,
            callbacks=[self.callback]
        )


if __name__ == '__main__':
    try:
        exp_start = Experiment(args.params_path)
        exp_start.run_experiment(args.number_trials)

    except FileNotFoundError:
        logger.exception("Configuration file not found. Path = %s", args.params_path)
    except json.JSONDecodeError as e:
        logger.exception("JSON decode error in %s: %s", args.params_path, e)
    except AttributeError as e:
        logger.exception("Attribute error: Проверьте имена полей в JSON файле. Детали: %s", e)
    except Exception as e:
        logger.exception("Unexpected fatal error occurred: %s", e)