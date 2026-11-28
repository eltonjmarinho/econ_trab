"""Camada View responsável pela exportação da tabela resumo (.csv, .tex, .pdf) e gráficos vetoriais (.pdf)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.eda_model import EdaBundle
from src.utils.config import EdaConfig


@dataclass(frozen=True)
class EdaOutputs:
    """Caminhos dos artefatos gerados pela análise exploratória."""

    summary_csv_path: Path
    firm_size_pdf_path: Path
    age_earnings_pdf_path: Path
    summary_tex_path: Path | None = None
    summary_pdf_path: Path | None = None


def _escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out


class EdaView:
    """Renderiza tabelas e gráficos vetoriais (.pdf) a partir dos dados calculados no Model."""

    def __init__(self, outputs_dir: Path, eda_config: EdaConfig | None = None) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.eda_config = eda_config or EdaConfig()

    def render_all(self, bundle: EdaBundle) -> EdaOutputs:
        """Exporta a tabela resumo (.csv, .tex, .pdf) e os dois gráficos vetoriais em PDF."""
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        summary_path = self.outputs_dir / self.eda_config.summary_csv_filename
        summary_tex_path = self.outputs_dir / self.eda_config.summary_tex_filename
        summary_pdf_path = self.outputs_dir / self.eda_config.summary_pdf_filename
        firm_size_pdf = self.outputs_dir / self.eda_config.firm_size_plot_filename
        age_earnings_pdf = self.outputs_dir / self.eda_config.age_earnings_plot_filename

        self.export_summary_csv(bundle, summary_path)
        self.export_summary_tex(bundle, summary_tex_path)
        self.export_summary_pdf(bundle, summary_pdf_path)
        self.plot_ln_salario_by_firm_size(bundle, firm_size_pdf)
        self.plot_age_earnings_by_education(bundle, age_earnings_pdf)

        return EdaOutputs(
            summary_csv_path=summary_path,
            summary_tex_path=summary_tex_path,
            summary_pdf_path=summary_pdf_path,
            firm_size_pdf_path=firm_size_pdf,
            age_earnings_pdf_path=age_earnings_pdf,
        )

    @staticmethod
    def export_summary_csv(bundle: EdaBundle, output_path: Path) -> Path:
        """Exporta a tabela resumo segmentada por sexo e nível de instrução em CSV."""
        bundle.summary_by_sex_education.to_csv(
            output_path, index=False, encoding="utf-8-sig"
        )
        return output_path

    @staticmethod
    def export_summary_tex(bundle: EdaBundle, output_path: Path) -> Path:
        """Exporta a tabela resumo (sexo x escolaridade) em LaTeX booktabs (.tex)."""
        df = bundle.summary_by_sex_education
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Estatísticas Descritivas da Remuneração por Sexo e Escolaridade — RAIS PB 2017}",
            r"\label{tab:resumo_sexo_escolaridade}",
            r"\small",
            r"\begin{tabular}{llrrrrrr}",
            r"\toprule",
            r"Sexo & Nível de Instrução & N & Média (R\$) & DP (R\$) & Mediana (R\$) & Média $\ln(w)$ & DP $\ln(w)$ \\",
            r"\midrule",
        ]

        for _, row in df.iterrows():
            sexo = _escape_latex(row["sexo"])
            edu = _escape_latex(row["nivel_instrucao"])
            n_val = f"{int(row['n_vinculos']):,}".replace(",", ".")
            lines.append(
                f"{sexo} & {edu} & {n_val} & "
                f"{float(row['remun_media']):.2f} & "
                f"{float(row['remun_desvio_padrao']):.2f} & "
                f"{float(row['remun_mediana']):.2f} & "
                f"{float(row['ln_salario_media']):.4f} & "
                f"{float(row['ln_salario_desvio_padrao']):.4f} \\\\"
            )

        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
                "",
            ]
        )
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path

    @staticmethod
    def export_summary_pdf(bundle: EdaBundle, output_path: Path) -> Path:
        """Renderiza a tabela resumo (sexo x escolaridade) em PDF vetorial via matplotlib."""
        df = bundle.summary_by_sex_education
        col_labels = [
            "Sexo",
            "Nível de Instrução",
            "N",
            "Média (R$)",
            "DP (R$)",
            "Mediana (R$)",
            "Média ln(w)",
            "DP ln(w)",
        ]
        cell_text = []
        for _, row in df.iterrows():
            cell_text.append(
                [
                    str(row["sexo"]),
                    str(row["nivel_instrucao"]),
                    f"{int(row['n_vinculos']):,}".replace(",", "."),
                    f"{float(row['remun_media']):,.2f}",
                    f"{float(row['remun_desvio_padrao']):,.2f}",
                    f"{float(row['remun_mediana']):,.2f}",
                    f"{float(row['ln_salario_media']):.4f}",
                    f"{float(row['ln_salario_desvio_padrao']):.4f}",
                ]
            )

        fig_height = max(4.5, 0.34 * len(cell_text) + 1.8)
        fig, ax = plt.subplots(figsize=(12.0, fig_height))
        ax.axis("off")
        ax.set_title(
            "Estatísticas Descritivas da Remuneração por Sexo e Escolaridade — RAIS PB 2017",
            fontsize=12.0,
            fontweight="bold",
            pad=12,
        )

        table = ax.table(
            cellText=cell_text,
            colLabels=col_labels,
            loc="center",
            cellLoc="right",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1.0, 1.35)

        for (r_idx, c_idx), cell in table.get_celld().items():
            if r_idx == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", weight="bold", ha="center")
            else:
                cell.set_facecolor("#f8f9fa" if r_idx % 2 == 0 else "white")
                if c_idx in (0, 1):
                    cell.set_text_props(ha="left")
            cell.set_edgecolor("#d0d7de")

        fig.tight_layout()
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path

    @staticmethod
    def plot_ln_salario_by_firm_size(bundle: EdaBundle, output_path: Path) -> Path:
        """Gera gráfico vetorial (.pdf) da distribuição de ln_salario por porte da empresa."""
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
        fig, ax = plt.subplots(figsize=(9.5, 5.6))

        order = list(bundle.firm_size_order)
        palette = sns.color_palette("viridis", n_colors=len(order))

        sns.violinplot(
            data=bundle.firm_size_data,
            x="porte_empresa",
            y="ln_salario",
            order=order,
            hue="porte_empresa",
            hue_order=order,
            palette=palette,
            inner=None,
            cut=0,
            alpha=0.35,
            legend=False,
            ax=ax,
        )
        sns.boxplot(
            data=bundle.firm_size_data,
            x="porte_empresa",
            y="ln_salario",
            order=order,
            width=0.22,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "#222222", "linewidth": 1.2},
            medianprops={"color": "#d62728", "linewidth": 2.0},
            whiskerprops={"color": "#222222", "linewidth": 1.1},
            capprops={"color": "#222222", "linewidth": 1.1},
            ax=ax,
        )

        stats_lookup = bundle.firm_size_stats.set_index("porte_empresa")
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max + 0.35)

        for idx, porte in enumerate(order):
            if porte in stats_lookup.index:
                row = stats_lookup.loc[porte]
                n_val = int(row["n_vinculos"])
                med_ln = float(row["ln_salario_mediana"])
                med_rs = float(row["remun_mediana"])
                ax.text(
                    idx,
                    y_max + 0.08,
                    f"Mediana: {med_ln:.2f} (R$ {med_rs:,.0f})\nn = {n_val:,}".replace(",", "."),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#222222",
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
                )

        ax.set_title(
            "Distribuição de ln(Salário) por Porte do Estabelecimento — RAIS PB 2017",
            fontsize=12.5,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("Porte do Estabelecimento (critério RAIS/SEBRAE)", fontsize=10.5)
        ax.set_ylabel("ln(Remuneração Média Nominal)", fontsize=10.5)
        sns.despine(ax=ax, top=True, right=True)
        fig.tight_layout()
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path

    @staticmethod
    def plot_age_earnings_by_education(bundle: EdaBundle, output_path: Path) -> Path:
        """Gera gráfico vetorial (.pdf) do perfil idade-rendimento por escolaridade."""
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
        fig, ax = plt.subplots(figsize=(10.5, 6.0))

        profile = bundle.age_earnings_profile
        groups = [
            g for g in bundle.education_plot_order
            if not profile[profile["escolaridade_grupo"] == g].empty
        ]
        palette = sns.color_palette("tab10", n_colors=max(len(groups), 1))

        for color, group_name in zip(palette, groups):
            sub = profile[profile["escolaridade_grupo"] == group_name]
            ax.plot(
                sub["idade"],
                sub["ln_salario_media"],
                label=group_name,
                color=color,
                linewidth=2.0,
            )
            ax.fill_between(
                sub["idade"],
                sub["ic95_inf"],
                sub["ic95_sup"],
                color=color,
                alpha=0.14,
            )

        ax.set_title(
            "Perfil Idade-Rendimento por Escolaridade (Média de ln(Salário) e IC 95%) — RAIS PB 2017",
            fontsize=12.0,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("Idade do Trabalhador (anos)", fontsize=10.5)
        ax.set_ylabel("Média de ln(Remuneração Média Nominal)", fontsize=10.5)
        ax.legend(
            title="Escolaridade",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=True,
            fontsize=9.0,
            title_fontsize=9.5,
        )
        sns.despine(ax=ax, top=True, right=True)
        fig.tight_layout()
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path
