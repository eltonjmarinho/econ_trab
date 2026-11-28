"""Camada View responsável pela apresentação do menu, andamento e resultados no CLI."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, TextIO

from src.models.data_model import CleaningReport
from src.models.econometrics_model import EconometricsBundle
from src.models.rais_downloader_model import DownloadResult
from src.views.econometrics_view import EconometricsOutputs
from src.views.eda_view import EdaOutputs


class ReportView:
    """Renderiza menu, avisos e resumos de execução sem conter lógica de negócio."""

    def __init__(
        self,
        output_stream: TextIO | None = None,
        input_fn: Callable[[str], str] | None = None,
    ) -> None:
        self._out = output_stream or sys.stdout
        self._input_fn = input_fn or input

    def display_menu(self) -> None:
        """Exibe o menu numérico interativo do pipeline MVC."""
        self._write_line("")
        self._write_line("=" * 68)
        self._write_line("PIPELINE DE ANÁLISE ECONÔMICA DA RAIS (PB 2017) — MENU MVC")
        self._write_line("=" * 68)
        self._write_line("  [1] Download da base de dados (PB2017.7z -> data/raw/)")
        self._write_line("  [2] Download do layout oficial da RAIS 2017 (data/raw/layouts/)")
        self._write_line("  [3] Exploração e tratamento dos dados (limpeza + resumo CSV)")
        self._write_line("  [4] Estimação econométrica progressiva (M1, M2, M3)")
        self._write_line("  [5] Geração de gráficos vetoriais (.pdf) e tabelas (.tex / .pdf)")
        self._write_line("  [6] Execução completa de todas as etapas em sequência")
        self._write_line("  [0] Sair")
        self._write_line("=" * 68)

    def prompt_menu_choice(self) -> str:
        """Solicita ao usuário o número da opção desejada."""
        return self._input_fn("Escolha uma opção [0-6]: ").strip()

    def display_warning(self, message: str) -> None:
        """Exibe uma mensagem de aviso destacada ao usuário."""
        self._write_line("-" * 68)
        self._write_line(f"[WARNING] {message}")
        self._write_line("-" * 68)

    def display_info(self, message: str) -> None:
        """Exibe uma mensagem informativa no terminal."""
        self._write_line(f"[INFO] {message}")

    def display_ingestion_start(
        self,
        host: str,
        remote_dir: str,
        filename: str,
        destination: Path,
    ) -> None:
        """Exibe o cabeçalho de início da Etapa 1 (microdados da RAIS)."""
        self._write_line("=" * 68)
        self._write_line("ETAPA 1 — INGESTÃO DE MICRODADOS DA RAIS (FTP)")
        self._write_line("=" * 68)
        self._write_line(f"Origem FTP : ftp://{host}{remote_dir}{filename}")
        self._write_line(f"Destino    : {destination}")
        self._write_line("-" * 68)

    def display_layout_ingestion_start(
        self,
        host: str,
        remote_dir: str,
        target_year: int,
        destination_dir: Path,
        filename: str | None = None,
    ) -> None:
        """Exibe o cabeçalho de início da Etapa 2 (layout oficial de vínculos)."""
        target_label = filename or f"descoberta automática (ano {target_year})"
        self._write_line("=" * 68)
        self._write_line("ETAPA 2 — INGESTÃO DO LAYOUT OFICIAL DA RAIS (VÍNCULOS)")
        self._write_line("=" * 68)
        self._write_line(f"Origem FTP : ftp://{host}{remote_dir}")
        self._write_line(f"Alvo       : {target_label}")
        self._write_line(f"Destino    : {destination_dir}")
        self._write_line("-" * 68)

    def display_download_result(self, result: DownloadResult) -> None:
        """Exibe o resumo formatado do resultado do download."""
        size_mb = result.bytes_downloaded / (1024 * 1024)

        if result.success and result.skipped:
            self._write_line(
                f"[IGNORADO] Arquivo já disponível em: {result.file_path}"
            )
            self._write_line(
                f"Tamanho    : {size_mb:.2f} MB ({result.bytes_downloaded:,} bytes)"
            )
        elif result.success:
            self._write_line(f"[SUCESSO]  Arquivo salvo em: {result.file_path}")
            self._write_line(
                f"Tamanho    : {size_mb:.2f} MB ({result.bytes_downloaded:,} bytes)"
            )
            self._write_line(f"Tentativas : {result.attempts}")
            self._write_line(f"Duração    : {result.elapsed_seconds:.2f}s")
        else:
            self._write_line("[ERRO]     Não foi possível concluir o download.")
            self._write_line(f"Tentativas : {result.attempts}")
            self._write_line(f"Duração    : {result.elapsed_seconds:.2f}s")
            self._write_line(
                f"Detalhe    : {result.error_message or 'Erro desconhecido'}"
            )

        self._write_line("=" * 68)

    def display_processing_start(self, source_path: Path, output_path: Path) -> None:
        """Exibe o cabeçalho da Etapa 3 (tratamento e limpeza econômica)."""
        self._write_line("=" * 68)
        self._write_line("ETAPA 3 — TRATAMENTO E LIMPEZA ECONÔMICA DOS DADOS")
        self._write_line("=" * 68)
        self._write_line(f"Entrada    : {source_path}")
        self._write_line(f"Saída      : {output_path}")
        self._write_line("-" * 68)

    def display_cleaning_report(self, report: CleaningReport) -> None:
        """Exibe o funil de auditoria da limpeza econômica."""
        self._write_line(f"Registros brutos lidos          : {report.raw_rows:,}")
        self._write_line(f"Após filtro vínculo ativo (31/12): {report.after_active_filter:,}")
        self._write_line(f"Após filtro idade (18 a 65 anos) : {report.after_age_filter:,}")
        self._write_line(f"Após filtro salário (>= R$ 937)  : {report.after_salary_filter:,}")
        self._write_line(f"Após limpeza nulos/ignorados     : {report.final_rows:,}")
        self._write_line(f"Taxa de retenção final           : {report.retention_rate:.2f}%")
        self._write_line(
            f"Experiências truncadas para 0    : {report.clipped_experience_count:,}"
        )
        self._write_line(f"Duração                          : {report.elapsed_seconds:.2f}s")
        self._write_line(f"[SUCESSO] Base limpa salva em    : {report.output_path}")
        self._write_line("=" * 68)

    def display_eda_start(self, outputs_dir: Path) -> None:
        """Exibe o cabeçalho da Etapa 4 (análise exploratória)."""
        self._write_line("=" * 68)
        self._write_line("ETAPA 4 — ANÁLISE EXPLORATÓRIA E VALIDAÇÃO ECONÔMICA (EDA)")
        self._write_line("=" * 68)
        self._write_line(f"Diretório de saída : {outputs_dir}")
        self._write_line("-" * 68)

    def display_eda_outputs(self, outputs: EdaOutputs) -> None:
        """Exibe os artefatos de EDA gerados."""
        self._write_line(f"[CSV] Tabela resumo sexo x instrução : {outputs.summary_csv_path}")
        if outputs.summary_tex_path is not None:
            self._write_line(f"[TEX] Tabela resumo sexo x instrução : {outputs.summary_tex_path}")
        if outputs.summary_pdf_path is not None:
            self._write_line(f"[PDF] Tabela resumo sexo x instrução : {outputs.summary_pdf_path}")
        self._write_line(f"[PDF] Distribuição ln_salario/porte  : {outputs.firm_size_pdf_path}")
        self._write_line(f"[PDF] Perfil idade-rendimento        : {outputs.age_earnings_pdf_path}")
        self._write_line("=" * 68)

    def display_econometrics_start(self, cluster_col: str, outputs_dir: Path) -> None:
        """Exibe o cabeçalho da Etapa 5 (Estimação Econométrica Progressiva)."""
        self._write_line("=" * 68)
        self._write_line("ETAPA 5 — ESTIMAÇÃO ECONOMÉTRICA PROGRESSIVA (PYFIXEST)")
        self._write_line("=" * 68)
        self._write_line(f"Cluster EP         : {cluster_col} (CRV1)")
        self._write_line(f"Diretório de saída : {outputs_dir}")
        self._write_line("-" * 68)

    def display_econometrics_summary(
        self, bundle: EconometricsBundle, outputs: EconometricsOutputs
    ) -> None:
        """Exibe resumo dos 3 modelos e caminhos dos artefatos econométricos."""
        coefs = bundle.coefficients_table
        for m in bundle.model_metrics:
            educ_row = coefs[(coefs["model_id"] == m.model_id) & (coefs["term"] == "anos_estudo")]
            fem_row = coefs[(coefs["model_id"] == m.model_id) & (coefs["term"] == "d_feminino")]
            educ_str = (
                f"{float(educ_row['coef'].iloc[0]):+.4f}{educ_row['stars'].iloc[0]}"
                if not educ_row.empty
                else "—"
            )
            fem_str = (
                f"{float(fem_row['coef'].iloc[0]):+.4f}{fem_row['stars'].iloc[0]} "
                f"({float(fem_row['pct_effect'].iloc[0]):+.1f}%)"
                if not fem_row.empty
                else "—"
            )
            self._write_line(
                f"{m.model_id} | N={m.n_obs:,} | Clusters={m.n_clusters} | "
                f"R²={m.r2:.4f} | Educ={educ_str} | Feminino={fem_str}"
            )
        self._write_line("-" * 68)
        self._write_line(f"Duração estimação                    : {bundle.elapsed_seconds:.2f}s")
        self._write_line(f"[CSV] Resultados regressões          : {outputs.results_csv_path}")
        self._write_line(f"[MD]  Tabela comparativa (M1/M2/M3)  : {outputs.comparison_md_path}")
        if outputs.comparison_tex_path is not None:
            self._write_line(f"[TEX] Tabela comparativa (M1/M2/M3)  : {outputs.comparison_tex_path}")
        if outputs.comparison_pdf_path is not None:
            self._write_line(f"[PDF] Tabela comparativa (M1/M2/M3)  : {outputs.comparison_pdf_path}")
        self._write_line(f"[PDF] Forest plot gênero e raça      : {outputs.forest_plot_pdf_path}")
        self._write_line("=" * 68)

    def _write_line(self, text: str) -> None:
        self._out.write(f"{text}\n")
        self._out.flush()
