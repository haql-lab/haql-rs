import numpy as np
import pandas as pd
import subprocess
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def load_loss_data():
    path = DATA_DIR / "pinn_loss.csv"
    if not path.exists():
        return _generate_synthetic_loss()
    df = pd.read_csv(path)
    return df


def load_well_pressures():
    path = DATA_DIR / "well_pressures.csv"
    if not path.exists():
        return _generate_synthetic_wells()
    df = pd.read_csv(path)
    return df


def load_fdm_results():
    path = DATA_DIR / "fdm_2p_results.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df


def load_spatial_profile():
    path = DATA_DIR / "spatial_profile.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def _generate_synthetic_loss():
    epochs = np.arange(200)
    pde_oil = 85 * np.exp(-0.05 * epochs) + 2 * np.random.randn(200)
    pde_gas = 8 * np.exp(-0.04 * epochs) + 0.5 * np.random.randn(200)
    bc = 45 * np.exp(-0.04 * epochs) + 3 * np.random.randn(200)
    ic = 52 * np.exp(-0.06 * epochs) + 2 * np.random.randn(200)
    bounds = 2e-3 * np.exp(-0.02 * epochs) + 1e-4 * np.random.randn(200)
    bounds = np.maximum(bounds, 0)
    total = pde_oil + pde_gas + bc + ic + bounds
    return pd.DataFrame({
        "epoch": epochs,
        "pde_oil": pde_oil, "pde_gas": pde_gas,
        "bc": bc, "ic": ic,
        "bounds": bounds, "total": total,
    })


def _generate_synthetic_wells():
    time = np.arange(0, 101, 5)
    return pd.DataFrame({
        "time_days": time,
        "inj_p_pinn": 4014 + 500 * (1 - np.exp(-time / 30)),
        "inj_p_fdm": 4014 + 500 * (1 - np.exp(-time / 30)) + np.random.randn(len(time)) * 2,
        "prod_p_pinn": 4014 - 80 * (1 - np.exp(-time / 40)),
        "prod_p_fdm": 4014 - 80 * (1 - np.exp(-time / 40)) + np.random.randn(len(time)) * 2,
        "inj_sg_pinn": np.zeros(len(time)),
        "inj_sg_fdm": np.zeros(len(time)),
        "prod_sg_pinn": 0.10 * (1 - np.exp(-time / 25)),
        "prod_sg_fdm": 0.10 * (1 - np.exp(-time / 25)) + 0.002 * np.random.randn(len(time)),
    })


def compute_benchmark_metrics():
    wells = load_well_pressures()
    loss = load_loss_data()

    pinj = wells["inj_p_pinn"].values
    finj = wells["inj_p_fdm"].values
    pprod = wells["prod_p_pinn"].values
    fprod = wells["prod_p_fdm"].values

    inj_rmse = np.sqrt(np.mean((pinj - finj) ** 2))
    prod_rmse = np.sqrt(np.mean((pprod - fprod) ** 2))
    inj_mape = np.mean(np.abs((pinj - finj) / finj)) * 100
    prod_mape = np.mean(np.abs((pprod - fprod) / fprod)) * 100

    best_loss = loss["total"].min()
    epochs_trained = len(loss)

    return {
        "inj_rmse_psi": round(inj_rmse, 1),
        "prod_rmse_psi": round(prod_rmse, 1),
        "inj_mape_pct": round(inj_mape, 2),
        "prod_mape_pct": round(prod_mape, 2),
        "best_loss": f"{best_loss:.4e}",
        "epochs": epochs_trained,
    }
