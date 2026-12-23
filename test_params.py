import numpy as np
import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from tqdm import trange

from EchoStateNetworks import EchoStateNetworks
import plot_res


logging.basicConfig(
    level=logging.WARNING,
    datefmt="%Y-%m-%d %H:%M:%S",
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("plot_test_params/test.log", encoding="utf-8"),
        logging.StreamHandler(),
    ]
)

logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Test ESN with fixed params over multiple weight generations.")
parser.add_argument('-f', '--params_path', help='Parameters file path', type=str, required=True)
parser.add_argument('-a', '--leaking_rate', type=float, required=True)
parser.add_argument('-s', '--spectral_radius', type=float, required=True)
parser.add_argument('-r', '--size_reservoir', type=int, required=True)
parser.add_argument('-g', '--group_size', help='Number of samples per plot', type=int, default=5)
args = parser.parse_args()

class TestParams:

    def __init__(self, params_path, test_model_params):
        params_path = Path(params_path)
        params = json.loads(
            params_path.read_text(encoding="utf-8"),
            object_hook=lambda d: SimpleNamespace(**d)
        )
        self.params = params
        
        self.warmup_len = int (params.timeWarmup / params.timestep)

        self.a = test_model_params["leaking_rate"]
        self.s = test_model_params["spectral_radius"]
        self.n = test_model_params["size_reservoir"]
        
        self.plot_dir = Path("plot_test_params")
        self.plot_dir.mkdir(parents=True, exist_ok=True)

        self.step = params.timestep
        self.warmup_len = int(round(params.timeWarmup / self.step))
        self.path_data = Path(params.pathSaveData)
        
        self.number_samples = params.numberSamples

        self.data_train = np.load(self.path_data / "ValidationData.npy")
        self.data_test = np.load(self.path_data / "TestData.npy")
        
        self.summary = []


    def start_test(self, group_size=5):
        number_tests = int (self.number_samples // group_size)
        
        for i in trange(number_tests, desc="Testing"):
            
            model_ESN = EchoStateNetworks(self.a, self.s, self.n, params=self.params)
            model_ESN.train(self.data_train)

            best_print, full_print, full_metrics = model_ESN.evaluate(self.data_test [i * group_size: (i+1) * group_size + 1])

            plot_res.plot_new_best(best_print, self.plot_dir, [i, ""], warmup_len = self.warmup_len)

            row = {
                "generation": i,
                "global": float(np.mean(full_metrics["global"])),
                "NRMSE": float(np.mean(full_metrics["NRMSE"])),
                "W_dist": float(np.mean(full_metrics["wasserstein_dist"])),
                "VPT": float(np.mean(full_metrics["VPT"])),
                "PSD_log": float(np.mean(full_metrics["psd_log_error"])),
                "PSD_l2": float(np.mean(full_metrics["psd_l2_error"])),
            }
            self.summary.append(row)

            logger.warning(
                "Generation %d: global = %.4f, NRMSE = %.4f, W_dist = %.4f, VPT = %.4f, PSD_log = %.4f, PSD_l2 = %.4f",
                i, row["global"], row["NRMSE"], row["W_dist"], row["VPT"], row["PSD_log"], row["PSD_l2"]
            )

        summary_path = self.plot_dir / f"summary_a{self.a}_s{self.s}_n{self.n}.json"
        summary_path.write_text(
            json.dumps(self.summary, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        globals_arr = np.array([r["global"] for r in self.summary])
        logger.warning(
            "Done. Global metric over %d generations: mean = %.4f, std = %.4f, min = %.4f, max = %.4f",
            number_tests, globals_arr.mean(), globals_arr.std(), globals_arr.min(), globals_arr.max()
        )


if __name__ == '__main__':
    Path("plot_test_params").mkdir(parents=True, exist_ok=True)
    try:
        test_model_params = {
            "leaking_rate": args.leaking_rate,
            "spectral_radius": args.spectral_radius,
            "size_reservoir": args.size_reservoir,
        }
        tester = TestParams(args.params_path, test_model_params)
        tester.start_test(group_size=args.group_size)

    except FileNotFoundError:
        logger.exception("Configuration or data file not found. Path = %s", args.params_path)
    except json.JSONDecodeError as e:
        logger.exception("JSON decode error in %s: %s", args.params_path, e)
    except AttributeError as e:
        logger.exception("Attribute error: проверьте имена полей в JSON файле. Детали: %s", e)
    except Exception as e:
        logger.exception("Unexpected fatal error occurred: %s", e)