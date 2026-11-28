"""Testes unitários para a camada Model (download FTP da RAIS e layout) e configuração."""

from __future__ import annotations

import ftplib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from src.models.rais_downloader_model import (
    RaisDownloaderModel,
    extract_covered_years,
    select_layout_filename,
)
from src.utils.config import FtpConfig, LayoutConfig, load_config


def _make_ftp_config(**overrides) -> FtpConfig:
    defaults = dict(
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
    )
    defaults.update(overrides)
    return FtpConfig(**defaults)


def _make_layout_config(**overrides) -> LayoutConfig:
    defaults = dict(
        remote_dir="/pdet/microdados/RAIS/Layouts/vinculos/",
        target_year=2017,
        filename=None,
        preferred_extensions=(".xlsx", ".xls", ".csv", ".pdf", ".7z"),
    )
    defaults.update(overrides)
    return LayoutConfig(**defaults)


def _make_successful_ftp_mock(
    payload: bytes,
    expected_filename: str = "PB2017.7z",
    nlst_entries: list[str] | None = None,
) -> MagicMock:
    ftp_mock = MagicMock(spec=ftplib.FTP)
    ftp_mock.size.return_value = len(payload)
    if nlst_entries is not None:
        ftp_mock.nlst.return_value = nlst_entries

    def _retrbinary(cmd, callback, blocksize=8192):
        assert cmd == f"RETR {expected_filename}"
        callback(payload)

    ftp_mock.retrbinary.side_effect = _retrbinary
    return ftp_mock


class TestRaisDownloaderModel(unittest.TestCase):
    """Valida carregamento de config, download FTP, descoberta de layout e retries."""

    def test_load_config_reads_project_settings(self) -> None:
        config = load_config()
        self.assertEqual(config.ftp.host, "ftp.mtps.gov.br")
        self.assertEqual(config.ftp.remote_dir, "/pdet/microdados/RAIS/2017/")
        self.assertEqual(config.ftp.filename, "PB2017.7z")
        self.assertEqual(
            config.layout.remote_dir, "/pdet/microdados/RAIS/Layouts/vínculos/"
        )
        self.assertEqual(config.ftp.encoding, "latin-1")
        self.assertEqual(config.layout.target_year, 2017)
        self.assertIsNone(config.layout.filename)
        self.assertEqual(config.paths.raw_data_dir.name, "raw")
        self.assertEqual(config.paths.layouts_dir.name, "layouts")

    def test_extract_covered_years_handles_exact_pairs_and_ranges(self) -> None:
        self.assertEqual(
            extract_covered_years("RAIS_vinculos_layout2017.xls"), {2017}
        )
        self.assertEqual(
            extract_covered_years("RAIS_vinculos_layout2016e2017.xls"), {2016, 2017}
        )
        self.assertEqual(
            extract_covered_years("RAIS_vinculos_layout2015a2018.xlsx"),
            {2015, 2016, 2017, 2018},
        )
        self.assertEqual(
            extract_covered_years("layout_2016e2018.xls"), {2016, 2018}
        )

    def test_select_layout_filename_prefers_most_specific_and_extension_priority(self) -> None:
        entries = [
            "RAIS_vinculos_layout2015a2018.xlsx",
            "RAIS_vinculos_layout2017.pdf",
            "RAIS_vinculos_layout2017.xls",
            "RAIS_vinculos_layout2018e2019.xls",
        ]
        selected = select_layout_filename(entries, target_year=2017)
        self.assertEqual(selected, "RAIS_vinculos_layout2017.xls")

    def test_select_layout_filename_matches_year_range_when_no_single_year(self) -> None:
        entries = [
            "/pdet/microdados/RAIS/Layouts/vinculos/RAIS_vinculos_layout2014.xls",
            "/pdet/microdados/RAIS/Layouts/vinculos/RAIS_vinculos_layout2016a2018.xls",
            "/pdet/microdados/RAIS/Layouts/vinculos/RAIS_vinculos_layout2019.xls",
        ]
        selected = select_layout_filename(entries, target_year=2017)
        self.assertEqual(selected, "RAIS_vinculos_layout2016a2018.xls")

    def test_select_layout_filename_raises_when_year_not_found(self) -> None:
        entries = [
            "RAIS_vinculos_layout2015.xls",
            "RAIS_vinculos_layout2018e2019.xls",
        ]
        with self.assertRaises(FileNotFoundError) as ctx:
            select_layout_filename(entries, target_year=2017)
        self.assertIn("2017", str(ctx.exception))
        self.assertIn("RAIS_vinculos_layout2015.xls", str(ctx.exception))

    def test_download_success_first_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            payload = b"7z-mock-binary-content-rais-pb-2017"
            ftp_mock = _make_successful_ftp_mock(payload)
            sleep_calls: list[float] = []

            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(),
                raw_data_dir=tmp_path,
                overwrite_existing=False,
                ftp_factory=lambda: ftp_mock,
                sleep_fn=sleep_calls.append,
            )

            result = model.download_rais_file()

            self.assertTrue(result.success)
            self.assertFalse(result.skipped)
            self.assertEqual(result.attempts, 1)
            self.assertEqual(result.bytes_downloaded, len(payload))
            self.assertEqual(result.expected_bytes, len(payload))
            self.assertEqual(result.file_path, tmp_path / "PB2017.7z")
            self.assertEqual(result.file_path.read_bytes(), payload)
            self.assertFalse((tmp_path / "PB2017.7z.part").exists())
            self.assertEqual(sleep_calls, [])
            ftp_mock.set_pasv.assert_called_once_with(True)
            ftp_mock.cwd.assert_called_once_with("/pdet/microdados/RAIS/2017/")
            ftp_mock.quit.assert_called_once()

    def test_download_layout_discovers_and_saves_in_layouts_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            layouts_dir = tmp_path / "layouts"
            payload = b"mock-xls-layout-2017"
            ftp_mock = _make_successful_ftp_mock(
                payload=payload,
                expected_filename="RAIS_vinculos_layout2017.xls",
                nlst_entries=[
                    "RAIS_vinculos_layout2016.xls",
                    "RAIS_vinculos_layout2017.xls",
                    "RAIS_vinculos_layout2018e2019.xls",
                ],
            )

            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(),
                raw_data_dir=tmp_path,
                layout_config=_make_layout_config(),
                layouts_dir=layouts_dir,
                ftp_factory=lambda: ftp_mock,
            )

            result = model.download_rais_layout()

            self.assertTrue(result.success)
            self.assertFalse(result.skipped)
            self.assertEqual(result.attempts, 1)
            self.assertEqual(
                result.file_path, layouts_dir / "RAIS_vinculos_layout2017.xls"
            )
            self.assertEqual(result.file_path.read_bytes(), payload)
            ftp_mock.cwd.assert_called_once_with(
                "/pdet/microdados/RAIS/Layouts/vinculos/"
            )

    def test_download_layout_retries_on_transient_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            layouts_dir = tmp_path / "layouts"
            payload = b"layout-apos-retry"

            failing_ftp = MagicMock(spec=ftplib.FTP)
            failing_ftp.nlst.side_effect = ftplib.error_temp("421 Timeout")
            success_ftp = _make_successful_ftp_mock(
                payload=payload,
                expected_filename="RAIS_vinculos_layout2016e2017.xls",
                nlst_entries=["RAIS_vinculos_layout2016e2017.xls"],
            )

            instances = iter([failing_ftp, success_ftp])
            sleep_calls: list[float] = []

            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(
                    max_retries=3, retry_delay_seconds=1.5, backoff_factor=2.0
                ),
                raw_data_dir=tmp_path,
                layout_config=_make_layout_config(),
                layouts_dir=layouts_dir,
                ftp_factory=lambda: next(instances),
                sleep_fn=sleep_calls.append,
            )

            result = model.download_rais_layout()

            self.assertTrue(result.success)
            self.assertEqual(result.attempts, 2)
            self.assertEqual(sleep_calls, [1.5])
            self.assertEqual(
                result.file_path, layouts_dir / "RAIS_vinculos_layout2016e2017.xls"
            )

    def test_download_layout_does_not_retry_when_year_missing_on_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ftp_mock = MagicMock(spec=ftplib.FTP)
            ftp_mock.nlst.return_value = ["RAIS_vinculos_layout2019.xls"]
            sleep_calls: list[float] = []

            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(max_retries=3),
                raw_data_dir=tmp_path,
                layout_config=_make_layout_config(target_year=2017),
                layouts_dir=tmp_path / "layouts",
                ftp_factory=lambda: ftp_mock,
                sleep_fn=sleep_calls.append,
            )

            result = model.download_rais_layout()

            self.assertFalse(result.success)
            self.assertEqual(result.attempts, 1)
            self.assertEqual(sleep_calls, [])
            self.assertIn("FileNotFoundError", result.error_message or "")

    def test_download_layout_skips_when_explicit_filename_already_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            layouts_dir = tmp_path / "layouts"
            layouts_dir.mkdir(parents=True, exist_ok=True)
            existing = layouts_dir / "RAIS_vinculos_layout2017.xls"
            existing.write_bytes(b"layout-ja-salvo")
            ftp_factory = MagicMock()

            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(),
                raw_data_dir=tmp_path,
                overwrite_existing=False,
                layout_config=_make_layout_config(
                    filename="RAIS_vinculos_layout2017.xls"
                ),
                layouts_dir=layouts_dir,
                ftp_factory=ftp_factory,
            )

            result = model.download_rais_layout()

            self.assertTrue(result.success)
            self.assertTrue(result.skipped)
            self.assertEqual(result.attempts, 0)
            ftp_factory.assert_not_called()

    def test_download_retries_after_transient_error_and_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            payload = b"conteudo-valido-apos-retry"
            failing_ftp = MagicMock(spec=ftplib.FTP)
            failing_ftp.connect.side_effect = TimeoutError("Tempo limite excedido")
            success_ftp = _make_successful_ftp_mock(payload)

            instances = iter([failing_ftp, success_ftp])
            sleep_calls: list[float] = []

            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(
                    max_retries=3, retry_delay_seconds=2.0, backoff_factor=2.0
                ),
                raw_data_dir=tmp_path,
                ftp_factory=lambda: next(instances),
                sleep_fn=sleep_calls.append,
            )

            result = model.download_rais_file()

            self.assertTrue(result.success)
            self.assertEqual(result.attempts, 2)
            self.assertEqual(result.file_path.read_bytes(), payload)
            self.assertEqual(sleep_calls, [2.0])

    def test_download_fails_after_exhausting_retries_and_cleans_part_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            def _broken_factory() -> MagicMock:
                ftp_mock = MagicMock(spec=ftplib.FTP)
                ftp_mock.size.return_value = 100

                def _retrbinary(cmd, callback, blocksize=8192):
                    callback(b"parcial")
                    raise ftplib.error_temp("421 Service not available")

                ftp_mock.retrbinary.side_effect = _retrbinary
                return ftp_mock

            sleep_calls: list[float] = []
            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(
                    max_retries=3, retry_delay_seconds=1.5, backoff_factor=2.0
                ),
                raw_data_dir=tmp_path,
                ftp_factory=_broken_factory,
                sleep_fn=sleep_calls.append,
            )

            result = model.download_rais_file()

            self.assertFalse(result.success)
            self.assertEqual(result.attempts, 3)
            self.assertIsNotNone(result.error_message)
            self.assertIn("error_temp", result.error_message or "")
            self.assertEqual(sleep_calls, [1.5, 3.0])
            self.assertFalse((tmp_path / "PB2017.7z").exists())
            self.assertFalse((tmp_path / "PB2017.7z.part").exists())

    def test_download_detects_size_mismatch_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            def _corrupted_factory() -> MagicMock:
                ftp_mock = MagicMock(spec=ftplib.FTP)
                ftp_mock.size.return_value = 500
                ftp_mock.retrbinary.side_effect = (
                    lambda cmd, cb, blocksize=8192: cb(b"curto")
                )
                return ftp_mock

            sleep_calls: list[float] = []
            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(max_retries=2, retry_delay_seconds=1.0),
                raw_data_dir=tmp_path,
                ftp_factory=_corrupted_factory,
                sleep_fn=sleep_calls.append,
            )

            result = model.download_rais_file()

            self.assertFalse(result.success)
            self.assertEqual(result.attempts, 2)
            self.assertIn("Integridade comprometida", result.error_message or "")
            self.assertEqual(sleep_calls, [1.0])

    def test_download_skips_when_file_already_exists_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            existing_file = tmp_path / "PB2017.7z"
            existing_file.write_bytes(b"arquivo-existente")
            ftp_factory = MagicMock()

            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(),
                raw_data_dir=tmp_path,
                overwrite_existing=False,
                ftp_factory=ftp_factory,
            )

            result = model.download_rais_file()

            self.assertTrue(result.success)
            self.assertTrue(result.skipped)
            self.assertEqual(result.attempts, 0)
            self.assertEqual(result.bytes_downloaded, len(b"arquivo-existente"))
            ftp_factory.assert_not_called()

    def test_raw_file_exists_and_find_existing_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            layouts_dir = tmp_path / "layouts"
            layouts_dir.mkdir()
            model = RaisDownloaderModel(
                ftp_config=_make_ftp_config(),
                raw_data_dir=tmp_path,
                layout_config=_make_layout_config(target_year=2017),
                layouts_dir=layouts_dir,
            )

            self.assertFalse(model.raw_file_exists())
            self.assertIsNone(model.find_existing_layout())

            (tmp_path / "PB2017.7z").write_bytes(b"dados")
            (layouts_dir / "RAIS_vinculos_layout2017.xls").write_bytes(b"layout")

            self.assertTrue(model.raw_file_exists())
            self.assertEqual(
                model.find_existing_layout(),
                layouts_dir / "RAIS_vinculos_layout2017.xls",
            )


if __name__ == "__main__":
    unittest.main()
