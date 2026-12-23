import json
import logging
from pathlib import Path
import argparse
from types import SimpleNamespace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.integrate import solve_ivp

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
args = parser.parse_args()


class LorenzDataGeneration:
    def __init__(self, params):
        self.t_step = params.timestep 
        self.stride = int(params.timeStride / self.t_step) 
        self.skipTime = params.skipTime
        self.numberSamples = params.numberSamplesGeneration
        
         
        self.tau = params.takens_offset
        self.lag_offset = int (round (self.tau / self.t_step))
        self.n_lags = params.number_lags
        
        self.l_warmup = int(params.timeWarmup / self.t_step)
        
        self.l_predict = int(params.timePredict / self.t_step) + self.l_warmup
        self.l_valid = int(params.timeValidation / self.t_step) + self.l_warmup + self.n_lags * self.lag_offset
        
        self.l_test = (self.numberSamples - 1) * self.stride + (self.l_predict + self.n_lags * self.lag_offset
        )
    
        

        self.l_full = int(self.skipTime // self.t_step) + self.l_valid + self.l_test
        
        self.timeStop = self.l_full * self.t_step 
        
        self.pathSave = Path(params.pathSaveData)
        self.pathSave.mkdir(parents=True, exist_ok=True)
        logger.warning("Initialization complete. Time stop: %.2f, Total steps: %d", self.timeStop, self.l_full)

    @staticmethod
    def lorenz(t, state, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
        x, y, z = state
        dxdt = sigma * (y - x)
        dydt = x * (rho - z) - y
        dzdt = x * y - beta * z
        return [dxdt, dydt, dzdt]
    
    def generate_data(self, null_pos=None):
        if null_pos is None:
            null_pos = [1.0, 1.0, 1.0]
            
        t_eval = np.arange(0.0, self.timeStop, self.t_step)
        logger.warning("Starting ODE integration...")

        sol = solve_ivp(
            fun=self.lorenz,
            t_span=[0.0, self.timeStop],
            y0=null_pos,
            method="RK45",
            t_eval=t_eval, 
            rtol=1e-6,
            atol=1e-10
        )
        
        if not sol.success:
            logger.error("Integration failed: %s", sol.message)
            raise RuntimeError(f"ODE integration failed: {sol.message}")
        
        skip_point = int(self.skipTime // self.t_step)
        serie = sol.y[0][skip_point:]
        serie = serie / np.max (serie)
        logger.warning("Integration successful. Series length after skip: %d", skip_point)
        
        valid_data = serie [:self.l_valid] 
    
        path_save_valid = self.pathSave / "ValidationData.npy"
        np.save (path_save_valid, valid_data)
        
        logger.warning(f"Validation data successfully saved. Length sequence: {len(valid_data)}. Path: {path_save_valid}")
        
        path_save_test = self.pathSave / "TestData.npy"
        test_data = serie[self.l_valid:]
        
        window_shape = self.l_predict + self.n_lags * self.lag_offset 
        test_data = sliding_window_view (test_data, window_shape = window_shape) [::self.stride]
    
        np.save (path_save_test, test_data)
        logger.warning(f"Test data successfully saved. Number samples: {self.numberSamples}. Length sample: {np.size (test_data, axis = 1)}. Path: {path_save_test}")
        


if __name__ == '__main__':
    try:
        logger.warning("Loading parameters from: %s", args.params_path)
        params = json.loads(
            Path(args.params_path).read_text(encoding="utf-8"),
            object_hook=lambda d: SimpleNamespace(**d)
        )
        

        generator = LorenzDataGeneration(params)
        generator.generate_data()
        
    except FileNotFoundError:
        logger.exception("Configuration file not found. Path = %s", args.params_path)
    except json.JSONDecodeError as e:
        logger.exception("JSON decode error in %s: %s", args.params_path, e)
    except AttributeError as e:
        logger.exception("Attribute error: Проверьте имена полей в JSON файле. Детали: %s", e)
    except Exception as e:
        logger.exception("Unexpected fatal error occurred: %s", e)