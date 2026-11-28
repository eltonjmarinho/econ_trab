"""Camada View responsável pela exportação dos resultados econométricos (.csv, .md, .tex, .pdf) e Forest Plot (.pdf)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.econometrics_model import EconometricsBundle, TERM_LABELS
from src.utils.config import EconometricsConfig


@dataclass(frozen=True)
class EconometricsOutputs:
    """Caminhos dos artefatos gerados pela etapa econométrica."""

    results_csv_path: Path
    comparison_md_path: Path
    forest_plot_pdf_path: Path
    comparison_tex_path: Path | None = None
    comparison_pdf_path: Path | None = None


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
        "²": r"$^2$",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out


class EconometricsView:
    """Renderiza tabelas econométricas e Forest Plot vetorial sem realizar estimações."""

    def __init__(
        self,
        outputs_dir: Path,
        econometrics_config: EconometricsConfig | None = None,
    ) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.config = econometrics_config or EconometricsConfig()

    def render_all(self, bundle: EconometricsBundle) -> EconometricsOutputs:
        """Exporta CSV, Markdown, LaTeX (.tex), tabela PDF e Forest Plot em PDF."""
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        csv_path = self.outputs_dir / self.config.results_csv_filename
        md_path = self.outputs_dir / self.config.comparison_md_filename
        tex_path = self.outputs_dir / self.config.comparison_tex_filename
        table_pdf_path = self.outputs_dir / self.config.comparison_pdf_filename
        pdf_path = self.outputs_dir / self.config.forest_plot_pdf_filename

        self.export_results_csv(bundle, csv_path)
        self.export_comparison_markdown(bundle, md_path)
        self.export_comparison_tex(bundle, tex_path)
        self.export_comparison_pdf(bundle, table_pdf_path)
        self.plot_forest_gender_race(bundle, pdf_path)

        return EconometricsOutputs(
            results_csv_path=csv_path,
            comparison_md_path=md_path,
            comparison_tex_path=tex_path,
            comparison_pdf_path=table_pdf_path,
            forest_plot_pdf_path=pdf_path,
        )

    @staticmethod
    def _build_ordered_terms_and_lookup(
        bundle: EconometricsBundle,
    ) -> tuple[list[str], dict[tuple[str, str], tuple[float, float, str]]]:
        coefs = bundle.coefficients_table
        ordered_terms = [
            t for t in TERM_LABELS.keys() if t in set(coefs["term"].tolist())
        ]
        for term in coefs["term"].unique():
            if term not in ordered_terms:
                ordered_terms.append(term)

        lookup: dict[tuple[str, str], tuple[float, float, str]] = {}
        for _, row in coefs.iterrows():
            lookup[(str(row["model_id"]), str(row["term"]))] = (
                float(row["coef"]),
                float(row["std_err"]),
                str(row["stars"]),
            )
        return ordered_terms, lookup

    @staticmethod
    def export_results_csv(bundle: EconometricsBundle, output_path: Path) -> Path:
        """Exporta todos os coeficientes, erros-padrão clusterizados e ICs 95% em CSV."""
        df = bundle.coefficients_table.copy()
        numeric_cols = ["coef", "std_err", "t_stat", "p_value", "ci_low", "ci_high", "pct_effect"]
        df[numeric_cols] = df[numeric_cols].round(6)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path

    @classmethod
    def export_comparison_markdown(
        cls, bundle: EconometricsBundle, output_path: Path
    ) -> Path:
        """Gera tabela acadêmica comparativa M1 | M2 | M3 em formato Markdown."""
        model_ids = [m.model_id for m in bundle.model_metrics]
        ordered_terms, lookup = cls._build_ordered_terms_and_lookup(bundle)

        lines = [
            "# Tabela Comparativa — Estimação Econométrica Progressiva (RAIS PB 2017)",
            "",
            f"**Variável dependente:** `ln_salario` | **Erros-padrão:** clusterizados por `{bundle.cluster_col}` (`CRV1`).",
            "",
            "| Variável | " + " | ".join(m.model_name for m in bundle.model_metrics) + " |",
            "| :--- | " + " | ".join(":---:" for _ in bundle.model_metrics) + " |",
        ]

        for term in ordered_terms:
            label = TERM_LABELS.get(term, term)
            cells = []
            for mid in model_ids:
                if (mid, term) in lookup:
                    coef_val, se_val, stars = lookup[(mid, term)]
                    cells.append(f"{coef_val:.4f}{stars}<br>({se_val:.4f})")
                else:
                    cells.append("—")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

        def _yes_no(flag: bool) -> str:
            return "Sim" if flag else "Não"

        lines.append(
            "| **Controles Demográficos (Sexo/Raça)** | "
            + " | ".join(_yes_no(m.has_demographic_controls) for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **Controles de Firma (Porte)** | "
            + " | ".join(_yes_no(m.has_firm_size_controls) for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **EF Grande Grupo Ocupacional (CBO 1º díg.)** | "
            + " | ".join(_yes_no(m.has_occupation_fe) for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **EF Setor (Divisão CNAE 2.0)** | "
            + " | ".join(_yes_no(m.has_sector_fe) for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **Observações (N)** | "
            + " | ".join(f"{m.n_obs:,}" for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **Clusters (Municípios)** | "
            + " | ".join(f"{m.n_clusters:,}" for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **$R^2$** | "
            + " | ".join(f"{m.r2:.4f}" for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **$R^2$ Ajustado** | "
            + " | ".join(f"{m.r2_adj:.4f}" for m in bundle.model_metrics)
            + " |"
        )
        lines.append(
            "| **$R^2$ Within** | "
            + " | ".join(
                f"{m.r2_within:.4f}" if m.r2_within is not None else "—"
                for m in bundle.model_metrics
            )
            + " |"
        )
        lines.extend(
            [
                "",
                "*Nota:* Erros-padrão clusterizados por município entre parênteses. "
                "Níveis de significância: `***` p < 0,01; `**` p < 0,05; `*` p < 0,10.",
                "",
            ]
        )

        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path

    @classmethod
    def export_comparison_tex(
        cls, bundle: EconometricsBundle, output_path: Path
    ) -> Path:
        """Gera tabela comparativa acadêmica M1 | M2 | M3 em LaTeX booktabs (.tex)."""
        model_ids = [m.model_id for m in bundle.model_metrics]
        ordered_terms, lookup = cls._build_ordered_terms_and_lookup(bundle)
        col_spec = "l" + "c" * len(model_ids)

        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Estimação Econométrica Progressiva — Equações de Salário (RAIS PB 2017)}",
            r"\label{tab:regressoes_progressivas}",
            r"\small",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            "Variável & "
            + " & ".join(_escape_latex(m.model_name) for m in bundle.model_metrics)
            + r" \\",
            r"\midrule",
        ]

        for term in ordered_terms:
            label = _escape_latex(TERM_LABELS.get(term, term))
            coef_cells = []
            se_cells = []
            for mid in model_ids:
                if (mid, term) in lookup:
                    coef_val, se_val, stars = lookup[(mid, term)]
                    coef_cells.append(f"{coef_val:.4f}{stars}")
                    se_cells.append(f"({se_val:.4f})")
                else:
                    coef_cells.append("--")
                    se_cells.append("")
            lines.append(f"{label} & " + " & ".join(coef_cells) + r" \\")
            lines.append(" & " + " & ".join(se_cells) + r" \\")

        def _yes_no(flag: bool) -> str:
            return "Sim" if flag else "Não"

        lines.append(r"\midrule")
        lines.append(
            "Controles Demográficos (Sexo/Raça) & "
            + " & ".join(_yes_no(m.has_demographic_controls) for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            "Controles de Firma (Porte) & "
            + " & ".join(_yes_no(m.has_firm_size_controls) for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            r"EF Ocupação (CBO 1º díg.) & "
            + " & ".join(_yes_no(m.has_occupation_fe) for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            r"EF Setor (Divisão CNAE 2.0) & "
            + " & ".join(_yes_no(m.has_sector_fe) for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            "Observações (N) & "
            + " & ".join(f"{m.n_obs:,}".replace(",", ".") for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            "Clusters (Municípios) & "
            + " & ".join(f"{m.n_clusters:,}".replace(",", ".") for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            r"$R^2$ & "
            + " & ".join(f"{m.r2:.4f}" for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            r"$R^2$ Ajustado & "
            + " & ".join(f"{m.r2_adj:.4f}" for m in bundle.model_metrics)
            + r" \\"
        )
        lines.append(
            r"$R^2$ Within & "
            + " & ".join(
                f"{m.r2_within:.4f}" if m.r2_within is not None else "--"
                for m in bundle.model_metrics
            )
            + r" \\"
        )
        lines.extend(
            [
                r"\bottomrule",
                rf"\multicolumn{{{len(model_ids) + 1}}}{{l}}{{\footnotesize \textit{{Nota:}} Variável dependente: $\ln(\text{{salário}})$. Erros-padrão clusterizados por {_escape_latex(bundle.cluster_col)} entre parênteses. $^{{***}}p<0,01$; $^{{**}}p<0,05$; $^{{*}}p<0,10$.}} \\",
                r"\end{tabular}",
                r"\end{table}",
                "",
            ]
        )

        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path

    @classmethod
    def export_comparison_pdf(
        cls, bundle: EconometricsBundle, output_path: Path
    ) -> Path:
        """Renderiza a tabela comparativa M1 | M2 | M3 em PDF vetorial via matplotlib."""
        model_ids = [m.model_id for m in bundle.model_metrics]
        ordered_terms, lookup = cls._build_ordered_terms_and_lookup(bundle)

        col_labels = ["Variável"] + [m.model_name for m in bundle.model_metrics]
        cell_text: list[list[str]] = []

        for term in ordered_terms:
            label = TERM_LABELS.get(term, term)
            row_cells = [label]
            for mid in model_ids:
                if (mid, term) in lookup:
                    coef_val, se_val, stars = lookup[(mid, term)]
                    row_cells.append(f"{coef_val:.4f}{stars} ({se_val:.4f})")
                else:
                    row_cells.append("—")
            cell_text.append(row_cells)

        def _yes_no(flag: bool) -> str:
            return "Sim" if flag else "Não"

        summary_rows = [
            ["Controles Demográficos (Sexo/Raça)"]
            + [_yes_no(m.has_demographic_controls) for m in bundle.model_metrics],
            ["Controles de Firma (Porte)"]
            + [_yes_no(m.has_firm_size_controls) for m in bundle.model_metrics],
            ["EF Ocupação (CBO 1º díg.)"]
            + [_yes_no(m.has_occupation_fe) for m in bundle.model_metrics],
            ["EF Setor (Divisão CNAE 2.0)"]
            + [_yes_no(m.has_sector_fe) for m in bundle.model_metrics],
            ["Observações (N)"]
            + [f"{m.n_obs:,}".replace(",", ".") for m in bundle.model_metrics],
            ["Clusters (Municípios)"]
            + [f"{m.n_clusters:,}".replace(",", ".") for m in bundle.model_metrics],
            ["R²"] + [f"{m.r2:.4f}" for m in bundle.model_metrics],
            ["R² Ajustado"] + [f"{m.r2_adj:.4f}" for m in bundle.model_metrics],
            ["R² Within"]
            + [
                f"{m.r2_within:.4f}" if m.r2_within is not None else "—"
                for m in bundle.model_metrics
            ],
        ]
        all_rows = cell_text + summary_rows

        fig_height = max(5.5, 0.36 * len(all_rows) + 2.0)
        fig, ax = plt.subplots(figsize=(12.5, fig_height))
        ax.axis("off")
        ax.set_title(
            "Tabela Comparativa — Estimação Econométrica Progressiva (RAIS PB 2017)\n"
            f"Variável dependente: ln(salário) | Erros-padrão clusterizados por {bundle.cluster_col} (CRV1)",
            fontsize=11.5,
            fontweight="bold",
            pad=14,
        )

        table = ax.table(
            cellText=all_rows,
            colLabels=col_labels,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1.0, 1.38)

        footer_start = len(cell_text) + 1
        for (r_idx, c_idx), cell in table.get_celld().items():
            if r_idx == 0:
                cell.set_facecolor("#1f3a52")
                cell.set_text_props(color="white", weight="bold", ha="center")
            elif r_idx >= footer_start:
                cell.set_facecolor("#eef2f6")
                if c_idx == 0:
                    cell.set_text_props(ha="left", weight="bold")
            else:
                cell.set_facecolor("#f9fafb" if r_idx % 2 == 0 else "white")
                if c_idx == 0:
                    cell.set_text_props(ha="left")
            cell.set_edgecolor("#d0d7de")

        fig.text(
            0.02,
            0.01,
            "Nota: Erros-padrão clusterizados por município entre parênteses. Significância: *** p < 0,01; ** p < 0,05; * p < 0,10.",
            fontsize=8.2,
            color="#444444",
        )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path

    @staticmethod
    def plot_forest_gender_race(bundle: EconometricsBundle, output_path: Path) -> Path:
        """Gera Forest Plot vetorial (.pdf) comparando gênero e raça antes (M2) e depois (M3) dos EF."""
        df = bundle.forest_plot_data
        if df.empty:
            raise ValueError("Dados do Forest Plot estão vazios.")

        sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
        terms = list(dict.fromkeys(df["term"].tolist()))
        labels = [TERM_LABELS.get(t, t) for t in terms]
        y_positions = {term: idx for idx, term in enumerate(terms)}

        fig, ax = plt.subplots(figsize=(10.5, max(5.2, 0.95 * len(terms) + 1.6)))
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.2, zorder=1)

        spec_styles = {
            "M2": {
                "offset": -0.15,
                "color": "#d95f02",
                "marker": "o",
                "label": "Modelo 2: Sem Efeitos Fixos (Controles Demográficos + Porte)",
            },
            "M3": {
                "offset": +0.15,
                "color": "#1b9e77",
                "marker": "s",
                "label": "Modelo 3: Com Efeitos Fixos (CBO 1º díg. + Divisão CNAE)",
            },
        }

        for model_id in ("M2", "M3"):
            sub = df[df["model_id"] == model_id]
            style = spec_styles[model_id]
            ys = [y_positions[t] + style["offset"] for t in sub["term"]]
            xs = sub["coef"].to_numpy()
            xerr_low = xs - sub["ci_low"].to_numpy()
            xerr_high = sub["ci_high"].to_numpy() - xs

            ax.errorbar(
                xs,
                ys,
                xerr=[xerr_low, xerr_high],
                fmt=style["marker"],
                color=style["color"],
                ecolor=style["color"],
                elinewidth=2.0,
                capsize=4,
                markersize=7.0,
                label=style["label"],
                zorder=3,
            )

            for x_val, y_val, hi_val, pct_val, stars in zip(
                xs, ys, sub["ci_high"], sub["pct_effect"], sub["stars"]
            ):
                ax.text(
                    hi_val + 0.008,
                    y_val,
                    f"{x_val:+.3f}{stars} ({pct_val:+.1f}%)",
                    va="center",
                    ha="left",
                    fontsize=8.4,
                    color=style["color"],
                    fontweight="semibold",
                )

        ax.set_yticks(range(len(terms)))
        ax.set_yticklabels(labels, fontsize=9.8)
        ax.invert_yaxis()

        x_min, x_max = ax.get_xlim()
        margin = max(0.08, (x_max - x_min) * 0.22)
        ax.set_xlim(x_min - 0.03, x_max + margin)

        ax.set_xlabel(
            "Coeficiente Estimado em ln(Salário) e IC 95% (EP Clusterizado por Município)",
            fontsize=10.2,
        )
        ax.set_title(
            "Forest Plot — Diferencial Salarial de Gênero e Raça Antes e Depois dos Efeitos Fixos\n"
            "RAIS Paraíba 2017 (Controle de Heterogeneidade Ocupacional e Setorial)",
            fontsize=11.8,
            fontweight="bold",
            pad=14,
        )
        ax.legend(
            loc="lower left",
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
            fontsize=8.8,
        )
        sns.despine(ax=ax, top=True, right=True)
        fig.tight_layout()
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path
