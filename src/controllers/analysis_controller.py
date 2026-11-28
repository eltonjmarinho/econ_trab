"""Camada Controller responsável por orquestrar o fluxo entre Model e View."""

from __future__ import annotations

import pandas as pd

from src.models.data_model import CleaningReport, DataModel
from src.models.econometrics_model import EconometricsBundle, EconometricsModel
from src.models.eda_model import EdaModel
from src.models.rais_downloader_model import DownloadResult, RaisDownloaderModel
from src.utils.config import AppConfig
from src.utils.logger import get_logger
from src.views.econometrics_view import EconometricsOutputs, EconometricsView
from src.views.eda_view import EdaOutputs, EdaView
from src.views.report_view import ReportView

logger = get_logger(__name__)


class AnalysisController:
    """Coordena a execução das etapas do pipeline respeitando a separação MVC."""

    def __init__(
        self,
        config: AppConfig,
        downloader_model: RaisDownloaderModel | None = None,
        data_model: DataModel | None = None,
        eda_model: EdaModel | None = None,
        econometrics_model: EconometricsModel | None = None,
        view: ReportView | None = None,
        eda_view: EdaView | None = None,
        econometrics_view: EconometricsView | None = None,
    ) -> None:
        self._config = config
        self._downloader_model = downloader_model or RaisDownloaderModel(
            ftp_config=config.ftp,
            raw_data_dir=config.paths.raw_data_dir,
            overwrite_existing=config.download.overwrite_existing,
            layout_config=config.layout,
            layouts_dir=config.paths.layouts_dir,
        )
        self._data_model = data_model or DataModel(
            raw_data_dir=config.paths.raw_data_dir,
            processed_data_dir=config.paths.processed_data_dir,
            processing_config=config.processing,
        )
        self._eda_model = eda_model or EdaModel(
            processing_config=config.processing,
            eda_config=config.eda,
        )
        self._econometrics_model = econometrics_model or EconometricsModel(
            processing_config=config.processing,
            econometrics_config=config.econometrics,
        )
        self._view = view or ReportView()
        self._eda_view = eda_view or EdaView(
            outputs_dir=config.paths.outputs_dir,
            eda_config=config.eda,
        )
        self._econometrics_view = econometrics_view or EconometricsView(
            outputs_dir=config.paths.outputs_dir,
            econometrics_config=config.econometrics,
        )

    def run_rais_ingestion(self) -> DownloadResult:
        """Orquestra a Etapa 1: microdados brutos da RAIS via Model e exibição na View."""
        self._view.display_ingestion_start(
            host=self._config.ftp.host,
            remote_dir=self._config.ftp.remote_dir,
            filename=self._config.ftp.filename,
            destination=self._downloader_model.destination_path,
        )

        logger.info("Controller iniciando ingestão de microdados da RAIS via Model.")
        result = self._downloader_model.download_rais_file()
        self._view.display_download_result(result)
        return result

    def download_rais_data_if_missing(self) -> DownloadResult | None:
        """Opção 1 do menu: baixa PB2017.7z ou exibe warning caso já exista em data/raw/."""
        if self._downloader_model.raw_file_exists():
            self._view.display_warning(
                f"A base de dados já existe em '{self._downloader_model.destination_path}'. "
                "Escolha outra opção no menu."
            )
            return None
        return self.run_rais_ingestion()

    def run_layout_ingestion(self) -> DownloadResult:
        """Orquestra a Etapa 2: descoberta e download do layout oficial de vínculos."""
        self._view.display_layout_ingestion_start(
            host=self._config.ftp.host,
            remote_dir=self._config.layout.remote_dir,
            target_year=self._config.layout.target_year,
            destination_dir=self._downloader_model.layouts_dir,
            filename=self._config.layout.filename,
        )

        logger.info(
            "Controller iniciando ingestão do layout de vínculos (%d) via Model.",
            self._config.layout.target_year,
        )
        result = self._downloader_model.download_rais_layout()
        self._view.display_download_result(result)
        return result

    def download_layout_if_missing(self) -> DownloadResult | None:
        """Opção 2 do menu: baixa o layout 2017 ou exibe warning caso já exista."""
        existing_layout = self._downloader_model.find_existing_layout()
        if existing_layout is not None:
            self._view.display_warning(
                f"O layout oficial de {self._config.layout.target_year} já existe em "
                f"'{existing_layout}'. Escolha outra opção no menu."
            )
            return None
        return self.run_layout_ingestion()

    def run_full_ingestion(self) -> list[DownloadResult]:
        """Orquestra a ingestão completa (microdados + layout oficial de vínculos)."""
        return [
            self.run_rais_ingestion(),
            self.run_layout_ingestion(),
        ]

    def run_data_processing(self) -> tuple[pd.DataFrame, CleaningReport]:
        """Orquestra a Etapa 3: tratamento, limpeza econômica e variáveis Mincerianas."""
        self._view.display_processing_start(
            source_path=self._data_model.raw_archive_path,
            output_path=self._data_model.processed_output_path,
        )
        logger.info("Controller iniciando tratamento e limpeza dos dados via DataModel.")
        cleaned_df, report = self._data_model.process_rais_data()
        self._view.display_cleaning_report(report)
        return cleaned_df, report

    def run_eda(self, processed_df: pd.DataFrame | None = None) -> EdaOutputs:
        """Orquestra a Etapa 4: cálculos no EdaModel e geração de CSV/TEX/PDF na EdaView."""
        self._view.display_eda_start(outputs_dir=self._config.paths.outputs_dir)
        df = (
            processed_df
            if processed_df is not None
            else self._data_model.load_processed_data()
        )
        logger.info("Controller iniciando análise exploratória via EdaModel e EdaView.")
        bundle = self._eda_model.build_eda_bundle(df)
        outputs = self._eda_view.render_all(bundle)
        self._view.display_eda_outputs(outputs)
        return outputs

    def run_econometrics(
        self, processed_df: pd.DataFrame | None = None
    ) -> tuple[EconometricsBundle, EconometricsOutputs]:
        """Orquestra a Etapa 5: estimação progressiva no Model e tabelas/forest plot na View."""
        self._view.display_econometrics_start(
            cluster_col=self._config.econometrics.cluster_col,
            outputs_dir=self._config.paths.outputs_dir,
        )
        df = (
            processed_df
            if processed_df is not None
            else self._data_model.load_processed_data()
        )
        logger.info("Controller iniciando estimação econométrica progressiva.")
        bundle = self._econometrics_model.run_progressive_models(df)
        outputs = self._econometrics_view.render_all(bundle)
        self._view.display_econometrics_summary(bundle, outputs)
        return bundle, outputs

    def run_generate_plots_and_tables(
        self, processed_df: pd.DataFrame | None = None
    ) -> tuple[EdaOutputs, EconometricsOutputs]:
        """Opção 5 do menu: gera todos os gráficos vetoriais (.pdf) e tabelas (.tex e .pdf)."""
        df = (
            processed_df
            if processed_df is not None
            else self._data_model.load_processed_data()
        )
        eda_outputs = self.run_eda(processed_df=df)
        _, econ_outputs = self.run_econometrics(processed_df=df)
        return eda_outputs, econ_outputs

    def run_pipeline(self) -> bool:
        """Executa o pipeline ponta a ponta: Ingestão -> Tratamento -> EDA -> Econometria."""
        ingestion_results = self.run_full_ingestion()
        if not all(item.success for item in ingestion_results):
            logger.error("Pipeline interrompido: falha na etapa de ingestão.")
            return False

        cleaned_df, _ = self.run_data_processing()
        self.run_eda(processed_df=cleaned_df)
        self.run_econometrics(processed_df=cleaned_df)
        return True

    def run_interactive_menu(self) -> int:
        """Orquestra o loop do menu numérico interativo no terminal."""
        while True:
            self._view.display_menu()
            try:
                choice = self._view.prompt_menu_choice()
            except (EOFError, KeyboardInterrupt):
                self._view.display_info("Execução encerrada pelo usuário.")
                return 0

            if choice == "0":
                self._view.display_info("Encerrando o pipeline. Até logo!")
                return 0
            elif choice == "1":
                self.download_rais_data_if_missing()
            elif choice == "2":
                self.download_layout_if_missing()
            elif choice == "3":
                try:
                    cleaned_df, _ = self.run_data_processing()
                    self.run_eda(processed_df=cleaned_df)
                except FileNotFoundError as exc:
                    self._view.display_warning(
                        f"{exc} Execute primeiro a opção [1] para baixar a base bruta."
                    )
            elif choice == "4":
                try:
                    self.run_econometrics()
                except FileNotFoundError as exc:
                    self._view.display_warning(
                        f"{exc} Execute primeiro a opção [3] para tratar os dados."
                    )
            elif choice == "5":
                try:
                    self.run_generate_plots_and_tables()
                except FileNotFoundError as exc:
                    self._view.display_warning(
                        f"{exc} Execute primeiro a opção [3] para gerar a base processada."
                    )
            elif choice == "6":
                self.run_pipeline()
            else:
                self._view.display_warning(
                    f"Opção inválida: '{choice}'. Escolha um número entre 0 e 6."
                )
