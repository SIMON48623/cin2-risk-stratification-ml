from __future__ import annotations

import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.data_io import read_analysis_dataset
from src.feature_sets import PRIMARY_FEATURES
from src.preprocessing import build_model_pipeline
from src.utils import ensure_parent, safe_to_csv


def _to_dense(x):
    if hasattr(x, "toarray"):
        return x.toarray()
    return np.asarray(x)


def fit_tree_pipeline(model_name: str = "xgboost"):
    df = read_analysis_dataset("primary")
    X = df[PRIMARY_FEATURES].copy()
    y = df["pathology_group"].astype(int).copy()

    pipe = build_model_pipeline(
        model_name=model_name,
        feature_names=PRIMARY_FEATURES,
        random_state=42,
    )
    pipe.fit(X, y)

    preprocessor = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["model"]

    X_trans = preprocessor.transform(X)
    X_trans = _to_dense(X_trans)
    feature_names = preprocessor.get_feature_names_out().tolist()

    return pipe, estimator, X, y, X_trans, feature_names


def _xgb_native_shap(estimator, X_trans):
    """
    用 XGBoost 原生 pred_contribs 计算 TreeSHAP 贡献，绕开 shap.TreeExplainer 与 booster 的兼容问题。
    输出:
    - shap_values: (n_samples, n_features)
    - base_values: scalar
    """
    booster = estimator.get_booster()
    dmatrix = xgb.DMatrix(X_trans)
    contribs = booster.predict(dmatrix, pred_contribs=True)

    # 最后一列是 bias/base value
    shap_values = contribs[:, :-1]
    base_values = float(np.mean(contribs[:, -1]))

    return shap_values, base_values


def _generic_tree_shap(estimator, X_trans):
    """
    给非 xgboost 树模型保留通用 TreeExplainer 路径。
    """
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_trans)

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]

    base_values = explainer.expected_value
    if isinstance(base_values, (list, tuple, np.ndarray)):
        base_values = np.asarray(base_values).reshape(-1)[-1]
    base_values = float(base_values)

    return shap_values, base_values


def get_tree_shap_values(estimator, X_trans):
    """
    优先使用 xgboost 原生 TreeSHAP。
    """
    if hasattr(estimator, "get_booster"):
        return _xgb_native_shap(estimator, X_trans)
    return _generic_tree_shap(estimator, X_trans)


def compute_tree_importance(model_name: str = "xgboost") -> pd.DataFrame:
    _, estimator, _, _, X_trans, feature_names = fit_tree_pipeline(model_name=model_name)

    shap_values, _ = get_tree_shap_values(estimator, X_trans)

    importance = np.abs(shap_values).mean(axis=0)

    out = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": importance,
            "model_name": model_name,
            "importance_source": "shap",
        }
    )
    return out.sort_values("importance_mean", ascending=False)


def export_tree_shap_bundle(model_name: str, output_dir: str | Path) -> dict[str, str]:
    output_dir = Path(output_dir)
    error_log = ensure_parent(output_dir / "shap_debug_error.txt")

    try:
        pipe, estimator, X, _, X_trans, feature_names = fit_tree_pipeline(model_name=model_name)

        shap_values, base_values = get_tree_shap_values(estimator, X_trans)

        importance = pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": np.abs(shap_values).mean(axis=0),
                "model_name": model_name,
                "importance_source": "shap",
            }
        ).sort_values("importance_mean", ascending=False)

        safe_to_csv(importance, output_dir / "shap_importance.csv")

        X_df = pd.DataFrame(X_trans, columns=feature_names)

        summary_path = ensure_parent(output_dir / "shap_summary_beeswarm.png")
        bar_path = ensure_parent(output_dir / "shap_importance_bar.png")
        waterfall_path = ensure_parent(output_dir / "shap_waterfall_case.png")

        # 1) 真正的 beeswarm
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values,
            X_df,
            feature_names=feature_names,
            show=False,
            max_display=12,
        )
        plt.tight_layout()
        plt.savefig(summary_path, bbox_inches="tight", dpi=300)
        plt.close()

        # 2) 真正的 SHAP bar plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values,
            X_df,
            feature_names=feature_names,
            plot_type="bar",
            show=False,
            max_display=12,
        )
        plt.tight_layout()
        plt.savefig(bar_path, bbox_inches="tight", dpi=300)
        plt.close()

        # 3) 代表病例 waterfall
        proba = pipe.predict_proba(X)[:, 1]
        representative_idx = int(np.argmax(proba))

        explanation = shap.Explanation(
            values=shap_values[representative_idx],
            base_values=base_values,
            data=np.asarray(X_trans[representative_idx]).reshape(-1),
            feature_names=feature_names,
        )

        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(waterfall_path, bbox_inches="tight", dpi=300)
        plt.close()

        error_log.write_text("SHAP finished successfully.\n", encoding="utf-8")

        return {
            "summary_path": str(summary_path),
            "bar_path": str(bar_path),
            "waterfall_path": str(waterfall_path),
        }

    except Exception as e:
        error_text = [
            "SHAP generation failed.\n",
            f"model_name={model_name}\n",
            f"exception_type={type(e).__name__}\n",
            f"exception_message={str(e)}\n\n",
            "traceback:\n",
            traceback.format_exc(),
        ]
        error_log.write_text("".join(error_text), encoding="utf-8")
        raise RuntimeError(
            f"SHAP generation failed. See: {error_log}"
        ) from e