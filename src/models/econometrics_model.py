"""Camada Model responsável pela Estimação Econométrica Progressiva (Mincer -> Controles -> Efeitos Fixos)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import pandas as pd
import pyfixest as pf

from src.utils.config import EconometricsConfig, ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

TERM_LABELS: dict[str, str] = {
    "Intercept": "Constante",
    "anos_estudo": "Anos de Estudo (Educ)",
    "experiencia": "Experiência (Exp)",
    "experiencia_quad": "Experiência² (Exp²)",
    "d_feminino": "Feminino (ref: Masculino)",
    "d_raca_preta": "Raça: Preta (ref: Branca)",
    "d_raca_parda": "Raça: Parda (ref: Branca)",
    "d_raca_amarela": "Raça: Amarela (ref: Branca)",
    "d_raca_indigena": "Raça: Indígena (ref: Branca)",
    "d_raca_nao_ident": "Raça: Não Identificada (ref: Branca)",
    "d_porte_pequena": "Porte: Pequena (ref: Micro)",
    "d_porte_media": "Porte: Média (ref: Micro)",
    "d_porte_grande": "Porte: Grande (ref: Micro)",
}

FOREST_PLOT_TERMS: tuple[str, ...] = (
    "d_feminino",
    "d_raca_preta",
    "d_raca_parda",
    "d_raca_amarela",
    "d_raca_indigena",
    "d_raca_nao_ident",
)


@dataclass(frozen=True)
class ModelFitMetrics:
    """Métricas de ajuste e especificação de um modelo estimado."""

    model_id: str
    model_name: str
    formula: str
    n_obs: int
    n_clusters: int
    r2: float
    r2_adj: float
    r2_within: float | None
    has_demographic_controls: bool
    has_firm_size_controls: bool
    has_occupation_fe: bool
    has_sector_fe: bool


@dataclass(frozen=True)
class EconometricsBundle:
    """Resultados estruturados dos 3 modelos progressivos prontos para a View."""

    coefficients_table: pd.DataFrame
    model_metrics: tuple[ModelFitMetrics, ...]
    forest_plot_data: pd.DataFrame
    cluster_col: str
    elapsed_seconds: float


class EconometricsModel:
    """Estima os três modelos progressivos com erros-padrão clusterizados por município."""

    def __init__(
        self,
        processing_config: ProcessingConfig | None = None,
        econometrics_config: EconometricsConfig | None = None,
    ) -> None:
        self.processing_config = processing_config or ProcessingConfig()
        self.config = econometrics_config or EconometricsConfig()

    def run_progressive_models(self, df: pd.DataFrame) -> EconometricsBundle:
        """Prepara variáveis e estima M1 (Mincer), M2 (+Controles) e M3 (+EF CBO/CNAE)."""
        if df.empty:
            raise ValueError("DataFrame processado está vazio; não é possível estimar modelos.")

        cluster_col = self.config.cluster_col
        if cluster_col not in df.columns:
            raise ValueError(
                f"Coluna de cluster '{cluster_col}' não encontrada na base processada. "
                "Reexecute o estágio --stage process para incluir a coluna 'municipio'."
            )

        start_time = time.monotonic()
        reg_df, control_terms = self.prepare_regression_dataframe(df)
        n_clusters = int(reg_df[cluster_col].nunique())
        if n_clusters < 2:
            raise ValueError(
                f"São necessários pelo menos 2 clusters em '{cluster_col}' para "
                f"erros-padrão clusterizados (encontrado: {n_clusters})."
            )

        mincer_terms = ["anos_estudo", "experiencia", "experiencia_quad"]
        rhs_m1 = " + ".join(mincer_terms)
        rhs_m2 = " + ".join(mincer_terms + control_terms)

        specs = [
            (
                "M1",
                "M1: Mincer Básico",
                f"ln_salario ~ {rhs_m1}",
                False,
                False,
                False,
                False,
            ),
            (
                "M2",
                "M2: + Controles Demográficos e Firma",
                f"ln_salario ~ {rhs_m2}",
                True,
                True,
                False,
                False,
            ),
            (
                "M3",
                "M3: + Efeitos Fixos (CBO 1º díg. + CNAE Div.)",
                f"ln_salario ~ {rhs_m2} | cbo_grande_grupo + cnae_divisao",
                True,
                True,
                True,
                True,
            ),
        ]

        coef_frames: list[pd.DataFrame] = []
        metrics_list: list[ModelFitMetrics] = []
        vcov = {"CRV1": cluster_col}

        for (
            model_id,
            model_name,
            formula,
            has_demo,
            has_firm,
            has_occ_fe,
            has_sec_fe,
        ) in specs:
            logger.info("Estimando %s | fórmula: %s | cluster: %s", model_id, formula, cluster_col)
            fit = pf.feols(fml=formula, data=reg_df, vcov=vcov)
            tidy_df = self._extract_tidy_coefficients(
                fit=fit,
                model_id=model_id,
                model_name=model_name,
            )
            coef_frames.append(tidy_df)

            r2_within_raw = getattr(fit, "_r2_within", None)
            r2_within = (
                float(r2_within_raw)
                if r2_within_raw is not None and not math.isnan(float(r2_within_raw))
                else None
            )

            adj_r2_raw = getattr(fit, "_adj_r2", getattr(fit, "_r2_adj", float("nan")))
            metrics_list.append(
                ModelFitMetrics(
                    model_id=model_id,
                    model_name=model_name,
                    formula=formula,
                    n_obs=int(fit._N),
                    n_clusters=n_clusters,
                    r2=float(fit._r2),
                    r2_adj=float(adj_r2_raw),
                    r2_within=r2_within,
                    has_demographic_controls=has_demo,
                    has_firm_size_controls=has_firm,
                    has_occupation_fe=has_occ_fe,
                    has_sector_fe=has_sec_fe,
                )
            )

        coefficients_table = pd.concat(coef_frames, ignore_index=True)
        forest_plot_data = self._build_forest_plot_data(coefficients_table)
        elapsed = time.monotonic() - start_time

        logger.info(
            "Estimação progressiva concluída em %.2fs (%d observações, %d clusters).",
            elapsed,
            metrics_list[-1].n_obs,
            n_clusters,
        )

        return EconometricsBundle(
            coefficients_table=coefficients_table,
            model_metrics=tuple(metrics_list),
            forest_plot_data=forest_plot_data,
            cluster_col=cluster_col,
            elapsed_seconds=elapsed,
        )

    def prepare_regression_dataframe(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[str]]:
        """Cria dummies explícitas com categorias de referência e códigos de efeitos fixos."""
        work = df.copy()
        work["cbo_grande_grupo"] = (
            work["cbo_ocupacao_2002"].astype(str).str.strip().str.zfill(6).str[0]
        )
        work["cnae_divisao"] = (
            work["clas_cnae_20"].astype(str).str.strip().str.zfill(5).str[:2]
        )
        work[self.config.cluster_col] = (
            work[self.config.cluster_col].astype(str).str.strip()
        )

        # Dummies demográficas (Referências: Masculino = 1, Branca = 2)
        work["d_feminino"] = (work["sexo_trab"] == 2).astype("int8")
        work["d_raca_preta"] = (work["raca_cor"] == 4).astype("int8")
        work["d_raca_parda"] = (work["raca_cor"] == 8).astype("int8")
        work["d_raca_amarela"] = (work["raca_cor"] == 6).astype("int8")
        work["d_raca_indigena"] = (work["raca_cor"] == 1).astype("int8")
        work["d_raca_nao_ident"] = (work["raca_cor"] == 9).astype("int8")

        # Dummies de porte do estabelecimento (Referência: Micro)
        pequena_codes = self.processing_config.tamestab_groups.get("Pequena", (5, 6))
        media_codes = self.processing_config.tamestab_groups.get("Média", (7, 8))
        grande_codes = self.processing_config.tamestab_groups.get("Grande", (9, 10))

        work["d_porte_pequena"] = work["tamestab"].isin(pequena_codes).astype("int8")
        work["d_porte_media"] = work["tamestab"].isin(media_codes).astype("int8")
        work["d_porte_grande"] = work["tamestab"].isin(grande_codes).astype("int8")

        candidate_controls = [
            "d_feminino",
            "d_raca_preta",
            "d_raca_parda",
            "d_raca_amarela",
            "d_raca_indigena",
            "d_raca_nao_ident",
            "d_porte_pequena",
            "d_porte_media",
            "d_porte_grande",
        ]
        # Mantém apenas dummies com variância positiva na amostra
        active_controls = [
            col for col in candidate_controls if 0 < int(work[col].sum()) < len(work)
        ]

        return work, active_controls

    @staticmethod
    def _extract_tidy_coefficients(
        fit: object,
        model_id: str,
        model_name: str,
    ) -> pd.DataFrame:
        """Converte a tabela tidy() do pyfixest para um DataFrame padronizado."""
        tidy = fit.tidy().reset_index()
        term_col = tidy.columns[0]
        tidy = tidy.rename(
            columns={
                term_col: "term",
                "Estimate": "coef",
                "Std. Error": "std_err",
                "t value": "t_stat",
                "Pr(>|t|)": "p_value",
                "2.5%": "ci_low",
                "97.5%": "ci_high",
            }
        )

        tidy["model_id"] = model_id
        tidy["model_name"] = model_name
        tidy["label"] = tidy["term"].map(lambda t: TERM_LABELS.get(str(t), str(t)))
        tidy["pct_effect"] = (np.exp(tidy["coef"]) - 1.0) * 100.0
        tidy["stars"] = tidy["p_value"].map(_significance_stars)

        cols = [
            "model_id",
            "model_name",
            "term",
            "label",
            "coef",
            "std_err",
            "t_stat",
            "p_value",
            "ci_low",
            "ci_high",
            "pct_effect",
            "stars",
        ]
        return tidy[cols]

    @staticmethod
    def _build_forest_plot_data(coefficients_table: pd.DataFrame) -> pd.DataFrame:
        """Filtra coeficientes de gênero e raça em M2 (Sem EF) vs. M3 (Com EF)."""
        sub = coefficients_table[
            coefficients_table["model_id"].isin(["M2", "M3"])
            & coefficients_table["term"].isin(FOREST_PLOT_TERMS)
        ].copy()

        order_map = {term: idx for idx, term in enumerate(FOREST_PLOT_TERMS)}
        sub["term_order"] = sub["term"].map(order_map)
        sub["spec_label"] = sub["model_id"].map(
            {
                "M2": "Sem Efeitos Fixos (M2)",
                "M3": "Com Efeitos Fixos CBO + CNAE (M3)",
            }
        )
        return sub.sort_values(["term_order", "model_id"]).reset_index(drop=True)


def _significance_stars(p_value: float) -> str:
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""
