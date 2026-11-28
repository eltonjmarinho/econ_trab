"""Camada Model responsável pelos cálculos agregados da Análise Exploratória (EDA)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils.config import EdaConfig, ProcessingConfig

SEX_LABELS: dict[int, str] = {
    1: "Masculino",
    2: "Feminino",
}

EDUCATION_LABELS: dict[int, str] = {
    1: "Analfabeto",
    2: "Até 5ª Incompleto",
    3: "5ª Completo Fundamental",
    4: "6ª a 9ª Fundamental",
    5: "Fundamental Completo",
    6: "Médio Incompleto",
    7: "Médio Completo",
    8: "Superior Incompleto",
    9: "Superior Completo",
    10: "Mestrado",
    11: "Doutorado",
}

EDUCATION_PLOT_GROUPS: dict[int, str] = {
    1: "Sem Instrução / Fund. Incompleto",
    2: "Sem Instrução / Fund. Incompleto",
    3: "Sem Instrução / Fund. Incompleto",
    4: "Sem Instrução / Fund. Incompleto",
    5: "Fundamental Completo",
    6: "Médio Incompleto",
    7: "Médio Completo",
    8: "Superior Incompleto",
    9: "Superior Completo",
    10: "Pós-Graduação (Mestrado/Doutorado)",
    11: "Pós-Graduação (Mestrado/Doutorado)",
}

EDUCATION_PLOT_ORDER: tuple[str, ...] = (
    "Sem Instrução / Fund. Incompleto",
    "Fundamental Completo",
    "Médio Incompleto",
    "Médio Completo",
    "Superior Incompleto",
    "Superior Completo",
    "Pós-Graduação (Mestrado/Doutorado)",
)


@dataclass(frozen=True)
class EdaBundle:
    """Conjunto de tabelas e estruturas prontas para renderização pela camada View."""

    summary_by_sex_education: pd.DataFrame
    firm_size_data: pd.DataFrame
    firm_size_stats: pd.DataFrame
    firm_size_order: tuple[str, ...]
    age_earnings_profile: pd.DataFrame
    education_plot_order: tuple[str, ...]


class EdaModel:
    """Realiza exclusivamente cálculos estatísticos e agregações para a camada View."""

    def __init__(
        self,
        processing_config: ProcessingConfig | None = None,
        eda_config: EdaConfig | None = None,
    ) -> None:
        self.processing_config = processing_config or ProcessingConfig()
        self.eda_config = eda_config or EdaConfig()

    def build_eda_bundle(self, df: pd.DataFrame) -> EdaBundle:
        """Calcula todos os agregados necessários para a tabela CSV e os gráficos PDF."""
        if df.empty:
            raise ValueError("DataFrame processado está vazio; não é possível executar EDA.")

        summary_df = self.compute_summary_by_sex_and_education(df)
        firm_size_data, firm_size_stats, firm_size_order = (
            self.compute_firm_size_distribution(df)
        )
        age_earnings_df = self.compute_age_earnings_profile(df)

        return EdaBundle(
            summary_by_sex_education=summary_df,
            firm_size_data=firm_size_data,
            firm_size_stats=firm_size_stats,
            firm_size_order=firm_size_order,
            age_earnings_profile=age_earnings_df,
            education_plot_order=EDUCATION_PLOT_ORDER,
        )

    def compute_summary_by_sex_and_education(self, df: pd.DataFrame) -> pd.DataFrame:
        """Gera tabela resumo com média, desvio-padrão e mediana por sexo e instrução."""
        grouped = (
            df.groupby(["sexo_trab", "grau_instr"], as_index=False)
            .agg(
                n_vinculos=("vl_remun_media_nom", "size"),
                remun_media=("vl_remun_media_nom", "mean"),
                remun_desvio_padrao=("vl_remun_media_nom", "std"),
                remun_mediana=("vl_remun_media_nom", "median"),
                ln_salario_media=("ln_salario", "mean"),
                ln_salario_desvio_padrao=("ln_salario", "std"),
                ln_salario_mediana=("ln_salario", "median"),
                idade_media=("idade", "mean"),
                experiencia_media=("experiencia", "mean"),
            )
            .sort_values(["sexo_trab", "grau_instr"])
            .reset_index(drop=True)
        )

        grouped["sexo"] = grouped["sexo_trab"].map(SEX_LABELS)
        grouped["nivel_instrucao"] = grouped["grau_instr"].map(EDUCATION_LABELS)

        ordered_cols = [
            "sexo_trab",
            "sexo",
            "grau_instr",
            "nivel_instrucao",
            "n_vinculos",
            "remun_media",
            "remun_desvio_padrao",
            "remun_mediana",
            "ln_salario_media",
            "ln_salario_desvio_padrao",
            "ln_salario_mediana",
            "idade_media",
            "experiencia_media",
        ]
        result = grouped[ordered_cols].copy()
        numeric_cols = [
            "remun_media",
            "remun_desvio_padrao",
            "remun_mediana",
            "ln_salario_media",
            "ln_salario_desvio_padrao",
            "ln_salario_mediana",
            "idade_media",
            "experiencia_media",
        ]
        result[numeric_cols] = result[numeric_cols].round(4)
        return result

    def compute_firm_size_distribution(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
        """Mapeia tamestab em Micro/Pequena/Média/Grande e calcula estatísticas por porte."""
        code_to_group: dict[int, str] = {}
        order = tuple(self.processing_config.tamestab_groups.keys())
        for label, codes in self.processing_config.tamestab_groups.items():
            for code in codes:
                code_to_group[code] = label

        firm_df = df[["tamestab", "ln_salario", "vl_remun_media_nom"]].copy()
        firm_df["porte_empresa"] = firm_df["tamestab"].map(code_to_group)
        firm_df = firm_df.dropna(subset=["porte_empresa"])
        firm_df["porte_empresa"] = pd.Categorical(
            firm_df["porte_empresa"], categories=list(order), ordered=True
        )

        stats = (
            firm_df.groupby("porte_empresa", observed=False, as_index=False)
            .agg(
                n_vinculos=("ln_salario", "size"),
                ln_salario_media=("ln_salario", "mean"),
                ln_salario_std=("ln_salario", "std"),
                ln_salario_mediana=("ln_salario", "median"),
                remun_mediana=("vl_remun_media_nom", "median"),
            )
        )
        return firm_df, stats, order

    def compute_age_earnings_profile(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcula o perfil idade-rendimento médio (ln_salario + IC 95%) por escolaridade."""
        work = df[["idade", "grau_instr", "ln_salario", "vl_remun_media_nom"]].copy()
        work["escolaridade_grupo"] = work["grau_instr"].map(EDUCATION_PLOT_GROUPS)

        profile = (
            work.groupby(["escolaridade_grupo", "idade"], as_index=False)
            .agg(
                n_vinculos=("ln_salario", "size"),
                ln_salario_media=("ln_salario", "mean"),
                ln_salario_std=("ln_salario", "std"),
                remun_media=("vl_remun_media_nom", "mean"),
            )
        )
        profile = profile[
            profile["n_vinculos"] >= self.eda_config.min_age_group_count
        ].copy()

        se = profile["ln_salario_std"].fillna(0.0) / np.sqrt(profile["n_vinculos"])
        profile["ic95_inf"] = profile["ln_salario_media"] - 1.96 * se
        profile["ic95_sup"] = profile["ln_salario_media"] + 1.96 * se

        profile["escolaridade_grupo"] = pd.Categorical(
            profile["escolaridade_grupo"],
            categories=list(EDUCATION_PLOT_ORDER),
            ordered=True,
        )
        return profile.sort_values(["escolaridade_grupo", "idade"]).reset_index(drop=True)
