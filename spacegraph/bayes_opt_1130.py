from pathlib import Path
import subprocess
import sys
import re
import json
import shlex

import numpy as np
import optuna
from optuna.samplers import GPSampler


# ========================================
# 実験設定
# ========================================

exp_dir = Path("./experiments_1130_bayes").resolve()
exp_dir.mkdir(parents=True, exist_ok=True)

seeds = [0, 1, 2, 3, 4]

n_trials = 20
n_startup_trials = 10

max_radius = 2000
wl_func = "db4"
stg_sigma = 0.5

min_scale_range = (75, 500)
stg_lambda_range = (0.01, 5.0)

max_iter = 2500
batch_size = 512


# ========================================
# 全実験共通の引数
# ========================================

base_args = [
    "--data_dir", "./data_collection/Place2Vec_center/",
    "--num_context_sample", "10",
    "--embed_dim", "64",
    "--dropout", "0.5",
    "--enc_agg", "mean",

    # Relative encoder
    "--model_type", "relative",
    "--num_rbf_anchor_pts", "0",
    "--spa_enc", "wlmultisol",
    "--spa_embed_dim", "64",
    "--freq", "16",
    "--max_radius", str(max_radius),
    "--min_radius", "10",
    "--spa_f_act", "relu",
    "--freq_init", "geometric",
    "--spa_enc_use_layn", "T",
    "--spa_enc_use_postmat", "T",

    # Wavelet
    "--wl_func", wl_func,

    # STG
    "--use_stg",
    "--stg_sigma", str(stg_sigma),

    # Global encoder
    "--g_spa_enc", "theory",
    "--g_spa_embed_dim", "64",
    "--g_freq", "32",
    "--g_max_radius", "40000",
    "--g_min_radius", "50",
    "--g_spa_f_act", "relu",
    "--g_freq_init", "geometric",
    "--g_spa_enc_use_layn", "T",
    "--g_spa_enc_use_postmat", "T",

    # FFN
    "--num_hidden_layer", "1",
    "--hidden_dim", "512",
    "--use_layn", "T",
    "--skip_connection", "T",

    # Decoder
    "--use_dec", "T",
    "--init_decoder_atten_type", "concat",
    "--init_decoder_atten_act", "leakyrelu",
    "--init_decoder_atten_f_act", "sigmoid",
    "--init_decoder_atten_num", "1",
    "--init_decoder_use_layn", "T",
    "--init_decoder_use_postmat", "T",

    "--decoder_atten_type", "concat",
    "--decoder_atten_act", "leakyrelu",
    "--decoder_atten_f_act", "sigmoid",
    "--decoder_atten_num", "1",
    "--decoder_use_layn", "T",
    "--decoder_use_postmat", "T",

    "--join_dec_type", "max",
    "--act", "sigmoid",

    # Optimization
    "--opt", "adam",
    "--lr", "0.001",
    "--max_iter", str(max_iter),
    "--batch_size", str(batch_size),
    "--log_every", "50",
    "--val_every", "50",
    "--cuda",
]


# ========================================
# ログからValidation MRRを抽出
# ========================================

mrr_pattern = re.compile(
    r"Iter:\s*(\d+);\s*100 Neg,\s*"
    r"Validate MRR:\s*([0-9.]+)"
)


def extract_best_mrr(log_path):

    text = log_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    matches = mrr_pattern.findall(text)

    if not matches:
        raise RuntimeError(
            f"Validation MRR not found: {log_path}"
        )

    best_iter, best_mrr = max(
        matches,
        key=lambda x: float(x[1])
    )

    return int(best_iter), float(best_mrr)


# ========================================
# 1 seed分の学習
# ========================================

def run_experiment(
    trial_dir,
    min_scale,
    stg_lambda,
    seed,
):

    seed_dir = trial_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    results_dir = seed_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = seed_dir / "console.log"

    args = [
        *base_args,
        "--model_dir", str(results_dir),
        "--log_dir", str(results_dir),
        "--seed", str(seed),
        "--min_scale", str(min_scale),
        "--stg_lambda", str(stg_lambda),
    ]

    command = [
        sys.executable,
        "-m",
        "spacegraph_codebase.Place2Vec.train",
        *args,
    ]

    # 実行コマンドの保存
    script = (
        "#!/bin/bash\n"
        "set -e\n"
        + shlex.join(command)
        + "\n"
    )

    (seed_dir / "run.sh").write_text(script)

    print(
        f"Running: scale={min_scale}, "
        f"lambda={stg_lambda:.6f}, "
        f"seed={seed}",
        flush=True
    )

    # 学習を実行
    # 標準出力と標準エラーを保存
    with log_path.open("w") as f:

        subprocess.run(
            command,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )

    # 最良Validation MRR
    best_iter, best_mrr = extract_best_mrr(log_path)

    print(
        f"Seed {seed}: "
        f"Best MRR={best_mrr:.6f}, "
        f"Iter={best_iter}",
        flush=True
    )

    return best_iter, best_mrr


# ========================================
# Optunaの目的関数
# ========================================

def objective(trial):

    min_scale = trial.suggest_int(
        "min_scale",
        min_scale_range[0],
        min_scale_range[1],
        log=True,
    )

    stg_lambda = trial.suggest_float(
        "stg_lambda",
        stg_lambda_range[0],
        stg_lambda_range[1],
        log=True,
    )

    trial_dir = (
        exp_dir
        / f"trial_{trial.number:04d}"
    )

    trial_dir.mkdir(parents=True, exist_ok=True)

    # パラメータを保存
    params = {
        "trial": trial.number,
        "min_scale": min_scale,
        "stg_lambda": stg_lambda,
        "max_radius": max_radius,
        "wl_func": wl_func,
        "stg_sigma": stg_sigma,
        "seeds": seeds,
    }

    (trial_dir / "params.json").write_text(
        json.dumps(params, indent=4)
    )

    seed_results = []

    for seed in seeds:

        best_iter, best_mrr = run_experiment(
            trial_dir=trial_dir,
            min_scale=min_scale,
            stg_lambda=stg_lambda,
            seed=seed,
        )

        seed_results.append({
            "seed": seed,
            "best_iter": best_iter,
            "best_mrr": best_mrr,
        })

    mrrs = [
        result["best_mrr"]
        for result in seed_results
    ]

    mean_mrr = float(np.mean(mrrs))

    std_mrr = (
        float(np.std(mrrs, ddof=1))
        if len(mrrs) > 1
        else 0.0
    )

    # Optunaに追加情報を保存
    trial.set_user_attr("std_mrr", std_mrr)
    trial.set_user_attr("seed_mrrs", mrrs)
    trial.set_user_attr(
        "best_iters",
        [r["best_iter"] for r in seed_results]
    )

    summary = {
        **params,
        "mean_mrr": mean_mrr,
        "std_mrr": std_mrr,
        "seed_results": seed_results,
    }

    (trial_dir / "summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print(
        f"Trial {trial.number}: "
        f"MRR={mean_mrr:.6f} "
        f"+/- {std_mrr:.6f}",
        flush=True
    )

    return mean_mrr


# ========================================
# Trial終了ごとにCSVを保存
# ========================================

def save_results(study, trial):

    study.trials_dataframe().to_csv(
        exp_dir / "trials.csv",
        index=False
    )


# ========================================
# ベイズ最適化
# ========================================

if __name__ == "__main__":

    sampler = GPSampler(
        seed=42,
        n_startup_trials=n_startup_trials,
        deterministic_objective=False,
    )

    study = optuna.create_study(
        study_name="relative_wl_stg",
        direction="maximize",
        sampler=sampler,
        storage=f"sqlite:///{exp_dir / 'study.db'}",
        load_if_exists=True,
    )

    # 過去の試行も含めて合計n_trials回
    remaining_trials = max(
        0,
        n_trials - len(study.trials)
    )

    study.optimize(
        objective,
        n_trials=remaining_trials,
        n_jobs=1,
        callbacks=[save_results],
    )

    print("\n========== Best result ==========")

    print("Best trial:", study.best_trial.number)
    print("Best MRR:", study.best_value)

    for key, value in study.best_params.items():
        print(f"{key}: {value}")

    best_result = {
        "trial": study.best_trial.number,
        "mean_mrr": study.best_value,
        "params": study.best_params,
        "user_attrs": study.best_trial.user_attrs,
    }

    (exp_dir / "best_result.json").write_text(
        json.dumps(best_result, indent=4)
    )