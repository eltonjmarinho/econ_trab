"""Testes unitários para a camada Controller (orquestração Model <-> View)."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from src.controllers.analysis_controller import AnalysisController
from src.models.data_model import CleaningReport, DataModel
from src.models.econometrics_model import EconometricsBundle, EconometricsModel, ModelFitMetrics
from src.models.eda_model import EdaModel
from src.models.rais_downloader_model import DownloadResult, RaisDownloaderModel
from src.views.econometrics_view import EconometricsOutputs, EconometricsView
from src.views.eda_view import EdaOutputs, EdaView
from src.utils.config import (
    AppConfig,
    DownloadConfig,
    FtpConfig,
    LayoutConfig,
    LoggingConfig,
    PathsConfig,
)
from src.views.report_view import ReportView


def _make_app_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        ftp=FtpConfig(
            host="ftp.mtps.gov.br",
            port=21,
            remote_dir="/pdet/microdados/RAIS/2017/",
            filename="PB2017.7z",
            username="anonymous",
            password="",
            passive_mode=True,
            timeout_seconds=30,
            max_retries=3,
            retry_delay_seconds=1.0,
            backoff_factor=2.0,
            chunk_size_bytes=1024,
        ),
        layout=LayoutConfig(
            remote_dir="/pdet/microdados/RAIS/Layouts/vinculos/",
            target_year=2017,
            filename=None,
            preferred_extensions=(".xlsx", ".xls", ".csv", ".pdf", ".7z"),
        ),
        paths=PathsConfig(
            raw_data_dir=tmp_path / "raw",
            layouts_dir=tmp_path / "raw" / "layouts",
            processed_data_dir=tmp_path / "processed",
            outputs_dir=tmp_path / "outputs",
        ),
        download=DownloadConfig(overwrite_existing=False),
        logging=LoggingConfig(level="INFO"),
    )


class TestAnalysisController(unittest.TestCase):
    """Valida a orquestração entre Model e View pelo Controller."""

    def test_controller_orchestrates_successful_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = _make_app_config(Path(tmp_dir))
            expected_path = config.paths.raw_data_dir / "PB2017.7z"
            expected_result = DownloadResult(
                success=True,
                file_path=expected_path,
                bytes_downloaded=2048,
                expected_bytes=2048,
                attempts=1,
                elapsed_seconds=0.42,
                skipped=False,
            )

            model_mock = MagicMock(spec=RaisDownloaderModel)
            model_mock.destination_path = expected_path
            model_mock.download_rais_file.return_value = expected_result

            buffer = io.StringIO()
            view = ReportView(output_stream=buffer)
            controller = AnalysisController(
                config=config, downloader_model=model_mock, view=view
            )

            result = controller.run_rais_ingestion()

            self.assertEqual(result, expected_result)
            model_mock.download_rais_file.assert_called_once()
            output = buffer.getvalue()
            self.assertIn("ETAPA 1", output)
            self.assertIn("[SUCESSO]", output)
            self.assertIn("PB2017.7z", output)

    def test_controller_orchestrates_failed_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = _make_app_config(Path(tmp_dir))
            expected_path = config.paths.raw_data_dir / "PB2017.7z"
            failed_result = DownloadResult(
                success=False,
                file_path=expected_path,
                bytes_downloaded=0,
                expected_bytes=None,
                attempts=3,
                elapsed_seconds=5.0,
                skipped=False,
                error_message="TimeoutError: conexão expirada",
            )

            model_mock = MagicMock(spec=RaisDownloaderModel)
            model_mock.destination_path = expected_path
            model_mock.download_rais_file.return_value = failed_result

            buffer = io.StringIO()
            view = ReportView(output_stream=buffer)
            controller = AnalysisController(
                config=config, downloader_model=model_mock, view=view
            )

            result = controller.run_rais_ingestion()

            self.assertFalse(result.success)
            model_mock.download_rais_file.assert_called_once()
            output = buffer.getvalue()
            self.assertIn("[ERRO]", output)
            self.assertIn("TimeoutError", output)

    def test_controller_orchestrates_layout_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = _make_app_config(Path(tmp_dir))
            expected_layout = config.paths.layouts_dir / "RAIS_vinculos_layout2017.xls"
            expected_result = DownloadResult(
                success=True,
                file_path=expected_layout,
                bytes_downloaded=65536,
                expected_bytes=65536,
                attempts=1,
                elapsed_seconds=0.85,
                skipped=False,
            )

            model_mock = MagicMock(spec=RaisDownloaderModel)
            model_mock.layouts_dir = config.paths.layouts_dir
            model_mock.download_rais_layout.return_value = expected_result

            buffer = io.StringIO()
            view = ReportView(output_stream=buffer)
            controller = AnalysisController(
                config=config, downloader_model=model_mock, view=view
            )

            result = controller.run_layout_ingestion()

            self.assertEqual(result, expected_result)
            model_mock.download_rais_layout.assert_called_once()
            output = buffer.getvalue()
            self.assertIn("ETAPA 2", output)
            self.assertIn("RAIS_vinculos_layout2017.xls", output)
            self.assertIn("[SUCESSO]", output)

    def test_controller_runs_full_ingestion_in_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = _make_app_config(Path(tmp_dir))
            data_result = DownloadResult(
                success=True,
                file_path=config.paths.raw_data_dir / "PB2017.7z",
                bytes_downloaded=1024,
                expected_bytes=1024,
                attempts=0,
                elapsed_seconds=0.01,
                skipped=True,
            )
            layout_result = DownloadResult(
                success=True,
                file_path=config.paths.layouts_dir / "RAIS_vinculos_layout2017.xls",
                bytes_downloaded=4096,
                expected_bytes=4096,
                attempts=1,
                elapsed_seconds=0.5,
                skipped=False,
            )

            model_mock = MagicMock(spec=RaisDownloaderModel)
            model_mock.destination_path = data_result.file_path
            model_mock.layouts_dir = config.paths.layouts_dir
            model_mock.download_rais_file.return_value = data_result
            model_mock.download_rais_layout.return_value = layout_result

            buffer = io.StringIO()
            view = ReportView(output_stream=buffer)
            controller = AnalysisController(
                config=config, downloader_model=model_mock, view=view
            )

            results = controller.run_full_ingestion()

            self.assertEqual(results, [data_result, layout_result])
            model_mock.download_rais_file.assert_called_once()
            model_mock.download_rais_layout.assert_called_once()
            output = buffer.getvalue()
            self.assertIn("[IGNORADO]", output)
            self.assertIn("[SUCESSO]", output)

    def test_controller_orchestrates_processing_and_eda(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = _make_app_config(Path(tmp_dir))
            report = CleaningReport(
                source_path=config.paths.raw_data_dir / "PB2017.7z",
                output_path=config.paths.processed_data_dir / "rais_pb_2017_processed.csv",
                raw_rows=100,
                after_active_filter=70,
                after_age_filter=65,
                after_salary_filter=60,
                final_rows=55,
                clipped_experience_count=2,
                elapsed_seconds=0.12,
            )
            eda_outputs = EdaOutputs(
                summary_csv_path=config.paths.outputs_dir / "resumo.csv",
                firm_size_pdf_path=config.paths.outputs_dir / "porte.pdf",
                age_earnings_pdf_path=config.paths.outputs_dir / "idade.pdf",
            )

            data_model_mock = MagicMock(spec=DataModel)
            data_model_mock.raw_archive_path = report.source_path
            data_model_mock.processed_output_path = report.output_path
            data_model_mock.process_rais_data.return_value = (MagicMock(), report)

            eda_model_mock = MagicMock(spec=EdaModel)
            eda_model_mock.build_eda_bundle.return_value = MagicMock()

            eda_view_mock = MagicMock(spec=EdaView)
            eda_view_mock.render_all.return_value = eda_outputs

            buffer = io.StringIO()
            view = ReportView(output_stream=buffer)
            controller = AnalysisController(
                config=config,
                data_model=data_model_mock,
                eda_model=eda_model_mock,
                view=view,
                eda_view=eda_view_mock,
            )

            df, cleaning_report = controller.run_data_processing()
            outputs = controller.run_eda(processed_df=df)

            self.assertEqual(cleaning_report, report)
            self.assertEqual(outputs, eda_outputs)
            data_model_mock.process_rais_data.assert_called_once()
            eda_model_mock.build_eda_bundle.assert_called_once_with(df)
            eda_view_mock.render_all.assert_called_once()
            output = buffer.getvalue()
            self.assertIn("ETAPA 3", output)
            self.assertIn("ETAPA 4", output)
            self.assertIn("55.00%", output)

    def test_controller_orchestrates_econometrics(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp_dir:
            config = _make_app_config(Path(tmp_dir))
            coefs_df = pd.DataFrame(
                [
                    {
                        "model_id": "M1",
                        "term": "anos_estudo",
                        "coef": 0.09,
                        "stars": "***",
                        "pct_effect": 9.4,
                    }
                ]
            )
            bundle = EconometricsBundle(
                coefficients_table=coefs_df,
                model_metrics=(
                    ModelFitMetrics(
                        model_id="M1",
                        model_name="M1: Mincer Básico",
                        formula="ln_salario ~ anos_estudo",
                        n_obs=1000,
                        n_clusters=20,
                        r2=0.35,
                        r2_adj=0.34,
                        r2_within=None,
                        has_demographic_controls=False,
                        has_firm_size_controls=False,
                        has_occupation_fe=False,
                        has_sector_fe=False,
                    ),
                ),
                forest_plot_data=pd.DataFrame(),
                cluster_col="municipio",
                elapsed_seconds=0.5,
            )
            econ_outputs = EconometricsOutputs(
                results_csv_path=config.paths.outputs_dir / "res.csv",
                comparison_md_path=config.paths.outputs_dir / "tab.md",
                forest_plot_pdf_path=config.paths.outputs_dir / "forest.pdf",
            )

            econ_model_mock = MagicMock(spec=EconometricsModel)
            econ_model_mock.run_progressive_models.return_value = bundle
            econ_view_mock = MagicMock(spec=EconometricsView)
            econ_view_mock.render_all.return_value = econ_outputs

            buffer = io.StringIO()
            view = ReportView(output_stream=buffer)
            controller = AnalysisController(
                config=config,
                econometrics_model=econ_model_mock,
                view=view,
                econometrics_view=econ_view_mock,
            )

            result_bundle, result_outputs = controller.run_econometrics(
                processed_df=MagicMock()
            )

            self.assertEqual(result_bundle, bundle)
            self.assertEqual(result_outputs, econ_outputs)
            econ_model_mock.run_progressive_models.assert_called_once()
            econ_view_mock.render_all.assert_called_once_with(bundle)
            output = buffer.getvalue()
            self.assertIn("ETAPA 5", output)
            self.assertIn("M1 | N=1,000", output)

    def test_interactive_menu_warns_when_files_exist_and_exits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = _make_app_config(Path(tmp_dir))
            model_mock = MagicMock(spec=RaisDownloaderModel)
            model_mock.destination_path = config.paths.raw_data_dir / "PB2017.7z"
            model_mock.layouts_dir = config.paths.layouts_dir
            model_mock.raw_file_exists.return_value = True
            model_mock.find_existing_layout.return_value = (
                config.paths.layouts_dir / "RAIS_vinculos_layout2017.xls"
            )

            choices = iter(["1", "2", "99", "0"])
            buffer = io.StringIO()
            view = ReportView(
                output_stream=buffer,
                input_fn=lambda _prompt: next(choices),
            )
            controller = AnalysisController(
                config=config,
                downloader_model=model_mock,
                view=view,
            )

            exit_code = controller.run_interactive_menu()

            self.assertEqual(exit_code, 0)
            model_mock.download_rais_file.assert_not_called()
            model_mock.download_rais_layout.assert_not_called()
            output = buffer.getvalue()
            self.assertIn("[WARNING] A base de dados já existe", output)
            self.assertIn("[WARNING] O layout oficial de 2017 já existe", output)
            self.assertIn("[WARNING] Opção inválida: '99'", output)
            self.assertIn("Encerrando o pipeline", output)


if __name__ == "__main__":
    unittest.main()
