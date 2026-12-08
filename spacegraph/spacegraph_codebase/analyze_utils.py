from pathlib import Path
import shlex
import pandas as pd
from spacegraph_codebase.trainer import make_args_parser, make_args_combine
import re
from spacegraph_codebase.utils import *
from spacegraph_codebase.Place2Vec.cur_data_utils import load_pointset
from torch import optim
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.collections import PatchCollection
import json
from PIL import Image
import torch

from spacegraph_codebase.trainer import Trainer
from spacegraph_codebase.data_utils import load_ng


"""accuracy metrics extraction from log file"""
def extract_test_metrics(log_file):
    text = Path(log_file).read_text(
        encoding="utf-8", errors="replace"
    )

    pattern = (
        r"Iter:\s*(\d+);\s*(\d+)\s+Neg,\s*"
        r"(Test|Validate)\s+MRR:\s*([\d.]+),\s*"
        r"HIT@1:\s*([\d.]+),\s*"
        r"HIT@5:\s*([\d.]+),\s*"
        r"HIT@10:\s*([\d.]+)"
    )

    matches = re.findall(pattern, text)

    result = {}

    for iteration, neg, split, mrr, hit1, hit5, hit10 in matches:
        prefix = "valid" if split == "Validate" else "test"

        result[f"{prefix}_mrr_{neg}neg"] = float(mrr)
        result[f"{prefix}_hit1_{neg}neg"] = float(hit1)
        result[f"{prefix}_hit5_{neg}neg"] = float(hit5)
        result[f"{prefix}_hit10_{neg}neg"] = float(hit10)
        result[f"{prefix}_iter_{neg}neg"] = int(iteration)

    return result

import re
from pathlib import Path


def extract_stg_metrics(log_file, scope="global"):
    text = Path(log_file).read_text(encoding="utf-8", errors="replace")

    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    prefix = rf"STG\s+\[{re.escape(scope)}\]:\s*"

    pattern_summary = re.compile(
        prefix
        + rf"selected=(\d+)/(\d+),\s*ratio=({number}),\s*"
        + rf"expected_active=({number}),\s*mean_prob=({number}),\s*"
        + rf"mean_gate=({number})"
    )
    pattern_gate = re.compile(
        prefix + r"gate_gt01=(\d+),\s*gate_gt05=(\d+),\s*gate_eq1=(\d+)"
    )
    pattern_mu = re.compile(
        prefix
        + rf"mu_min=({number}),\s*mu_max=({number}),\s*mu_mean=({number})"
        + r"(?:,\s*\(mu<=0\)\.sum\(\)\s*=\s*(\d+))?"
    )

    result = {}

    for line in text.splitlines():
        match = pattern_summary.search(line)
        if match:
            selected, total, ratio, expected, mean_prob, mean_gate = match.groups()
            result = {
                "stg_total": int(total),
                "stg_selected": int(selected),
                "stg_expected_active": float(expected),
                "stg_mean_prob": float(mean_prob),
                "stg_selected_ratio": float(ratio),
                "stg_mean_gate": float(mean_gate),
            }
            continue

        if not result:
            continue

        match = pattern_gate.search(line)
        if match:
            gt01, gt05, eq1 = match.groups()
            result.update({
                "stg_gate_gt01": int(gt01),
                "stg_gate_gt05": int(gt05),
                "stg_gate_eq1": int(eq1),
            })
            continue

        match = pattern_mu.search(line)
        if match:
            mu_min, mu_max, mu_mean, mu_nonpositive = match.groups()
            result.update({
                "mu_min": float(mu_min),
                "mu_max": float(mu_max),
                "mu_mean": float(mu_mean),
            })
            if mu_nonpositive is not None:
                result["mu_nonpositive"] = int(mu_nonpositive)

    return result

def make_results_df(exp_dir: Path):
    parser = make_args_parser()

    scripts_dir = Path(exp_dir / "scripts")
    results_dir = Path(exp_dir / "results")

    records = []

    for sh_file in sorted(scripts_dir.glob("*.sh")):
        command = sh_file.read_text(encoding="utf-8")

        # 行末の \ による改行を結合
        command = command.replace("\\\n", " ")

        # コメント・空行を除外し、単語に分割
        tokens = shlex.split(command, comments=True)

        # trainモジュールの位置を探す
        module_name = "spacegraph_codebase.Place2Vec.train"

        if module_name not in tokens:
            print(f"SKIP: {sh_file.name}")
            continue

        start = tokens.index(module_name) + 1
        args_list = tokens[start:]

        args = parser.parse_args(args_list)
        args_com = make_args_combine(args)

        log_file = Path(results_dir) / f"{args_com.lstrip('/')}.log"
        
        record = vars(args).copy()
        record["script"] = sh_file.name
        record["args_com"] = args_com
        record["log_file"] = str(log_file)
        record["log_exists"] = log_file.exists()

        records.append(record)

    df = pd.DataFrame(records)

    print(f"実験数: {len(df)}")
    print(f"ログあり: {df['log_exists'].sum()}")

    for i, row in df.iterrows():
        log_file = Path(row["log_file"])

        if not log_file.is_file():
            continue

        metrics = extract_test_metrics(log_file)

        for key, value in metrics.items():
            df.loc[i, key] = value

        metrics = extract_stg_metrics(log_file)

        for key, value in metrics.items():
            df.loc[i, key] = value

    df_path = Path(exp_dir) / "experiments_results.csv"

    df.to_csv(
        df_path,
        index=False,
        encoding="utf-8-sig"
    )
    print(f"結果を {df_path} に保存しました。")
    return df

def make_enc_dec(args):
    # 1. PointSetを読み込む
    pointset, feature_embedding = load_pointset(
        data_dir=args.data_dir,
        embed_dim=args.embed_dim,
        do_feature_sampling=False
    )

    if args.cuda:
        from spacegraph_codebase.utils import cudify
        pointset.feature_embed_lookup = cudify(feature_embedding)

    # 2. NeighborGraphを読み込む
    data_dir = Path(args.data_dir)

    train_ng_list = load_ng(
        str(data_dir / "neighborgraphs_training.pkl")
    )
    val_ng_list = load_ng(
        str(data_dir / "neighborgraphs_validation.pkl")
    )
    test_ng_list = load_ng(
        str(data_dir / "neighborgraphs_test.pkl")
    )

    # 3. 学習時と同じTrainerでモデルを構築
    trainer = Trainer(
        args=args,
        pointset=pointset,
        train_ng_list=train_ng_list,
        val_ng_list=val_ng_list,
        test_ng_list=test_ng_list,
        feature_embedding=feature_embedding,
        console=False
    )

    # 4. 学習済み重みをロード
    model_path = Path(trainer.model_file)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    trainer.load_model()

    # 5. 評価モードに変更
    trainer.enc_dec.eval()

    return trainer.enc_dec


def plot_stg_survival_by_scale_multisol(
    module,
    threshold=0.5,
    save_dir=None,
):
    assert module.stg is not None, "STG is not enabled"

    # STGゲートの値（評価時）
    gate = module.stg.mu.detach().cpu().clamp(0, 1).numpy()

    # 基底点とスケール
    bases = module.bases.detach().cpu().numpy()
    scales = module.scales.detach().cpu().numpy()

    unique_scales = np.unique(scales)

    # 各基底点に対応するSTGゲートを復元
    # j=0: 4種類、j>=1: 3種類
    n0 = module.n_level0

    gate_level0 = gate[:n0 * 4].reshape(n0, 4)
    gate_other = gate[n0 * 4:].reshape(-1, 3)

    # 各基底点で生き残った基底の割合
    survival = np.concatenate([
        (gate_level0 > threshold).mean(axis=1),
        (gate_other > threshold).mean(axis=1)
    ])

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    xmin, xmax, ymin, ymax = module.extent

    for scale in unique_scales:
        mask = scales == scale

        xy = bases[mask]
        values = survival[mask]

        fig, ax = plt.subplots(figsize=(8, 10))

        sc = ax.scatter(
            xy[:, 0],
            xy[:, 1],
            c=values,
            cmap="viridis",
            vmin=0,
            vmax=1,
            s=80,
            marker="s",
            edgecolors="none"
        )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")

        ax.set_title(
            f"Scale = {scale:g} m\n"
            f"Survival rate = {values.mean():.3f}"
        )

        fig.colorbar(
            sc,
            ax=ax,
            label="Fraction of active wavelet bases"
        )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        if save_dir is not None:
            fig.savefig(
                save_dir / f"stg_scale_{scale:g}.png",
                dpi=150,
                bbox_inches="tight"
            )

        plt.show()
        plt.close(fig)

def _extract_stg_coeff_by_scale_multisol(module):
    """
    STGの mu を基底タイプごとに復元する。
    返り値:
        result[scale] = {
            "bases": (n_basis, 2),
            "phph": (n_basis,),   # j=0 以外は None
            "phps": (n_basis,),
            "psph": (n_basis,),
            "psps": (n_basis,),
        }
    """
    assert module.stg is not None, "module.stg is None"
    
    gate = module.stg.mu.detach().cpu().clamp(0, 1).numpy()
    bases = module.bases.detach().cpu().numpy()
    scales = module.scales.detach().cpu().numpy()

    n0 = module.n_level0

    # j=0 部分
    # make_input_embeds 内の
    # level0 = cat([phph.unsqueeze(-1), level0], dim=-1)
    # より、順序は [φφ, (元の3種類...)] になっている
    level0_gate = gate[:n0 * 4].reshape(n0, 4)

    # ここで「元の3種類」の順序は wlfunc の実装に依存
    # 通常ここでは [φψ, ψφ, ψψ] と仮定する
    # もし違えばここを入れ替えてください
    phph0 = level0_gate[:, 0]
    phps0 = level0_gate[:, 1]
    psph0 = level0_gate[:, 2]
    psps0 = level0_gate[:, 3]

    result = {}

    unique_scales = np.unique(scales)
    min_scale = unique_scales.min()

    # j=0
    mask0 = scales == min_scale
    bases0 = bases[mask0]
    result[min_scale] = {
        "bases": bases0,
        "phph": phph0,
        "phps": phps0,
        "psph": psph0,
        "psps": psps0,
    }

    # j>=1
    other_scales = unique_scales[unique_scales != min_scale]
    other_gate = gate[n0 * 4:].reshape(-1, 3)

    start = 0
    for sc in other_scales:
        mask = scales == sc
        cnt = mask.sum()
        part = other_gate[start:start + cnt]
        start += cnt

        result[sc] = {
            "bases": bases[mask],
            "phph": None,          # j>=1 には存在しない
            "phps": part[:, 0],
            "psph": part[:, 1],
            "psps": part[:, 2],
        }

    return result


def plot_stg_basis_type_map_multisol(
    module,
    save_dir=None,
    show=True,
    dpi=150,
    img_path="map_cache/las_vegas.png",
    img_extent_path="map_cache/las_vegas_extent.json"
):
    data = _extract_stg_coeff_by_scale_multisol(module)

    if img_path is not None:
        img_path = Path(img_path)
        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        img = Image.open(img_path)

        with open(img_extent_path) as f:
            img_extent = json.load(f)["extent"]

    xmin, xmax, ymin, ymax = module.extent

    colors = {
        "phph": "#d62728",  # 赤
        "phps": "#1f77b4",  # 青
        "psph": "#2ca02c",  # 緑
        "psps": "#ff7f0e",  # オレンジ
    }

    # 各区画の相対位置
    offsets = {
        "phph": (0, 1),  # 左上
        "phps": (1, 1),  # 右上
        "psph": (0, 0),  # 左下
        "psps": (1, 0),  # 右下
    }

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for scale, d in sorted(data.items()):

        bases = d["bases"]
        half = scale / 2

        fig, ax = plt.subplots(figsize=(9, 12))

        if img_path is not None:
            ax.imshow(
                img,
                extent=img_extent,
                origin="upper",
                alpha=0.5,
                zorder=0
            )

        patches = []
        facecolors = []

        # 各基底点に一辺scaleの正方形を配置
        for i, (x, y) in enumerate(bases):

            for key in ["phph", "phps", "psph", "psps"]:

                dx, dy = offsets[key]

                rect = Rectangle(
                    (x + dx * half, y + dy * half),
                    half,
                    half
                )

                patches.append(rect)

                vals = d[key]

                if vals is None:
                    rgba = (0, 0, 0, 0)
                else:
                    alpha = float(vals[i])
                    rgb = plt.matplotlib.colors.to_rgb(colors[key])
                    rgba = (*rgb, alpha)

                facecolors.append(rgba)

        # 4分割した区画
        collection = PatchCollection(
            patches,
            facecolor=facecolors,
            edgecolor="none",
            zorder=2
        )
        ax.add_collection(collection)

        # 正方形全体の外枠
        outer_patches = []

        for i, (x, y) in enumerate(bases):
            active = any(
                d[key] is not None and d[key][i] > 0
                for key in ["phph", "phps", "psph", "psps"]
            )

            if active:
                outer_patches.append(
                    Rectangle((x, y), scale, scale)
                )

        outer_collection = PatchCollection(
            outer_patches,
            facecolor="none",
            edgecolor="black",
            linewidth=0.35,
            alpha=0.5,
            zorder=3
        )
        ax.add_collection(outer_collection)

        # 平均ゲート値と非ゼロ率
        all_values = np.concatenate([
            d[key]
            for key in ["phph", "phps", "psph", "psps"]
            if d[key] is not None
        ])

        mean_gate = all_values.mean()
        active_rate = (all_values > 0).mean()

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")

        ax.set_title(
            f"STG basis map | Scale = {scale:g} m\n"
            f"Mean gate = {mean_gate:.3f}, "
            f"Active rate = {active_rate:.3%}"
        )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        legend_handles = [
            Patch(facecolor=c, edgecolor="black", label=label)
            for label, c in zip(
                ["φφ", "φψ", "ψφ", "ψψ"],
                colors.values()
            )
        ]

        ax.legend(
            handles=legend_handles,
            loc="upper right"
        )

        fig.tight_layout()

        if save_dir is not None:
            fig.savefig(
                save_dir / f"stg_scale_{scale:g}.png",
                dpi=dpi,
                bbox_inches="tight"
            )

        if show:
            plt.show()

        plt.close(fig)

        print(
            f"Scale {scale:g} m | "
            f"Basis points: {len(bases)} | "
            f"Mean gate: {mean_gate:.4f} | "
            f"Active: {active_rate:.2%}"
        )