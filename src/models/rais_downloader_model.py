"""Camada Model responsável pela ingestão via FTP dos microdados e layouts da RAIS."""

from __future__ import annotations

from dataclasses import dataclass
import ftplib
import os
from pathlib import Path, PurePosixPath
import re
import time
from typing import Callable, Iterable
import unicodedata

from src.utils.config import FtpConfig, LayoutConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

_YEAR_RANGE_PATTERN = re.compile(
    r"(19\d{2}|20\d{2})\s*(?:a|-|_|ate|até)\s*(19\d{2}|20\d{2})",
    flags=re.IGNORECASE,
)
_SINGLE_YEAR_PATTERN = re.compile(r"(19\d{2}|20\d{2})")


@dataclass(frozen=True)
class DownloadResult:
    """Resultado estruturado da operação de download FTP."""

    success: bool
    file_path: Path
    bytes_downloaded: int
    expected_bytes: int | None
    attempts: int
    elapsed_seconds: float
    skipped: bool = False
    error_message: str | None = None


def extract_covered_years(filename: str) -> set[int]:
    """Extrai o conjunto de anos cobertos pelo nome de um arquivo de layout."""
    stem = Path(filename).stem
    years: set[int] = set()

    for match in _YEAR_RANGE_PATTERN.finditer(stem):
        start_year, end_year = int(match.group(1)), int(match.group(2))
        if start_year <= end_year:
            years.update(range(start_year, end_year + 1))

    for match in _SINGLE_YEAR_PATTERN.finditer(stem):
        years.add(int(match.group(1)))

    return years


def select_layout_filename(
    remote_entries: Iterable[str],
    target_year: int,
    preferred_extensions: tuple[str, ...] = (".xlsx", ".xls", ".csv", ".pdf", ".7z"),
) -> str:
    """Seleciona de forma determinística o arquivo de layout compatível com o ano alvo.

    Prioridade de desempate:
      1. Menor amplitude de anos cobertos (ex.: arquivo exclusivo de 2017 antes de 2015a2018).
      2. Extensão mais bem posicionada em `preferred_extensions`.
      3. Ordem alfabética.
    """
    normalized_files: list[str] = []
    for entry in remote_entries:
        cleaned = entry.strip()
        if not cleaned or cleaned.endswith("/"):
            continue
        basename = PurePosixPath(cleaned).name
        if basename in {".", ".."} or "." not in basename:
            continue
        normalized_files.append(basename)

    ext_rank = {ext.lower(): idx for idx, ext in enumerate(preferred_extensions)}
    default_rank = len(ext_rank)

    candidates: list[tuple[int, int, str]] = []
    for filename in normalized_files:
        covered_years = extract_covered_years(filename)
        if target_year in covered_years:
            suffix = Path(filename).suffix.lower()
            candidates.append(
                (len(covered_years), ext_rank.get(suffix, default_rank), filename)
            )

    if not candidates:
        available = ", ".join(sorted(normalized_files)) or "(diretório vazio)"
        raise FileNotFoundError(
            f"Nenhum arquivo de layout compatível com o ano {target_year} encontrado. "
            f"Arquivos disponíveis: {available}"
        )

    candidates.sort(key=lambda item: (item[0], item[1], item[2].lower()))
    return candidates[0][2]


class RaisDownloaderModel:
    """Isola toda a lógica de conexão FTP, descoberta, download, integridade e retries."""

    def __init__(
        self,
        ftp_config: FtpConfig,
        raw_data_dir: Path,
        overwrite_existing: bool = False,
        layout_config: LayoutConfig | None = None,
        layouts_dir: Path | None = None,
        ftp_factory: Callable[[], ftplib.FTP] = ftplib.FTP,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._ftp_config = ftp_config
        self._raw_data_dir = Path(raw_data_dir)
        self._overwrite_existing = overwrite_existing
        self._layout_config = layout_config
        self._layouts_dir = (
            Path(layouts_dir)
            if layouts_dir is not None
            else (self._raw_data_dir / "layouts")
        )
        self._ftp_factory = ftp_factory
        self._sleep_fn = sleep_fn

    @property
    def destination_path(self) -> Path:
        """Caminho completo de destino do arquivo de microdados em data/raw/."""
        return self._raw_data_dir / self._ftp_config.filename

    @property
    def layouts_dir(self) -> Path:
        """Diretório local onde os arquivos de layout são armazenados."""
        return self._layouts_dir

    def raw_file_exists(self) -> bool:
        """Verifica se o arquivo de microdados já está presente e não vazio em data/raw/."""
        dest = self.destination_path
        return dest.exists() and dest.is_file() and dest.stat().st_size > 0

    def find_existing_layout(self) -> Path | None:
        """Retorna o caminho de um layout compatível já salvo em data/raw/layouts/, se houver."""
        if self._layout_config is None or not self._layouts_dir.exists():
            return None

        if self._layout_config.filename is not None:
            candidate = self._layouts_dir / self._layout_config.filename
            if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
            return None

        local_files = [
            p.name
            for p in self._layouts_dir.iterdir()
            if p.is_file() and p.stat().st_size > 0 and not p.name.startswith(".")
        ]
        if not local_files:
            return None

        try:
            matched = select_layout_filename(
                remote_entries=local_files,
                target_year=self._layout_config.target_year,
                preferred_extensions=self._layout_config.preferred_extensions,
            )
            return self._layouts_dir / matched
        except FileNotFoundError:
            return None

    def download_rais_file(self) -> DownloadResult:
        """Baixa o arquivo de microdados configurado da RAIS via FTP com retries."""
        return self._download_with_retries(
            remote_dir=self._ftp_config.remote_dir,
            destination_dir=self._raw_data_dir,
            filename=self._ftp_config.filename,
        )

    def download_rais_layout(self) -> DownloadResult:
        """Identifica e baixa o layout oficial de vínculos compatível com o ano configurado."""
        if self._layout_config is None:
            raise ValueError(
                "LayoutConfig não foi configurado nesta instância de RaisDownloaderModel."
            )

        return self._download_with_retries(
            remote_dir=self._layout_config.remote_dir,
            destination_dir=self._layouts_dir,
            filename=self._layout_config.filename,
            target_year=self._layout_config.target_year,
            preferred_extensions=self._layout_config.preferred_extensions,
        )

    def _download_with_retries(
        self,
        remote_dir: str,
        destination_dir: Path,
        filename: str | None = None,
        target_year: int | None = None,
        preferred_extensions: tuple[str, ...] = (".xlsx", ".xls", ".csv", ".pdf", ".7z"),
    ) -> DownloadResult:
        """Executa download (direto ou com descoberta) aplicando retries e backoff."""
        start_time = time.monotonic()
        destination_dir.mkdir(parents=True, exist_ok=True)

        if filename is not None:
            direct_dest = destination_dir / filename
            if (
                direct_dest.exists()
                and direct_dest.stat().st_size > 0
                and not self._overwrite_existing
            ):
                existing_size = direct_dest.stat().st_size
                logger.info(
                    "Arquivo %s já existe (%d bytes) e overwrite_existing=False. "
                    "Download ignorado.",
                    direct_dest,
                    existing_size,
                )
                return DownloadResult(
                    success=True,
                    file_path=direct_dest,
                    bytes_downloaded=existing_size,
                    expected_bytes=existing_size,
                    attempts=0,
                    elapsed_seconds=time.monotonic() - start_time,
                    skipped=True,
                )

        last_error: str | None = None
        last_dest_path = destination_dir / (filename or f"layout_{target_year or 'rais'}")
        max_retries = self._ftp_config.max_retries
        label = filename or f"layout {target_year}"

        for attempt in range(1, max_retries + 1):
            temp_path: Path | None = None
            try:
                logger.info(
                    "Tentativa %d/%d: conectando a %s:%d (%s)",
                    attempt,
                    max_retries,
                    self._ftp_config.host,
                    self._ftp_config.port,
                    remote_dir,
                )
                result_dest, bytes_downloaded, expected_bytes, skipped = (
                    self._connect_and_transfer(
                        remote_dir=remote_dir,
                        destination_dir=destination_dir,
                        filename=filename,
                        target_year=target_year,
                        preferred_extensions=preferred_extensions,
                    )
                )
                last_dest_path = result_dest
                elapsed = time.monotonic() - start_time

                if skipped:
                    return DownloadResult(
                        success=True,
                        file_path=result_dest,
                        bytes_downloaded=bytes_downloaded,
                        expected_bytes=expected_bytes,
                        attempts=attempt,
                        elapsed_seconds=elapsed,
                        skipped=True,
                    )

                logger.info(
                    "Download concluído com sucesso em %.2fs (%d bytes) -> %s",
                    elapsed,
                    bytes_downloaded,
                    result_dest,
                )
                return DownloadResult(
                    success=True,
                    file_path=result_dest,
                    bytes_downloaded=bytes_downloaded,
                    expected_bytes=expected_bytes,
                    attempts=attempt,
                    elapsed_seconds=elapsed,
                    skipped=False,
                )
            except FileNotFoundError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.error("Erro definitivo ao localizar %s: %s", label, last_error)
                return DownloadResult(
                    success=False,
                    file_path=last_dest_path,
                    bytes_downloaded=0,
                    expected_bytes=None,
                    attempts=attempt,
                    elapsed_seconds=time.monotonic() - start_time,
                    skipped=False,
                    error_message=last_error,
                )
            except (
                *ftplib.all_errors,
                TimeoutError,
                ConnectionError,
                OSError,
                ValueError,
            ) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Falha na tentativa %d/%d ao baixar %s: %s",
                    attempt,
                    max_retries,
                    label,
                    last_error,
                )
                if temp_path is not None:
                    self._cleanup_temp_file(temp_path)

                if attempt < max_retries:
                    delay = self._ftp_config.retry_delay_seconds * (
                        self._ftp_config.backoff_factor ** (attempt - 1)
                    )
                    logger.info(
                        "Aguardando %.1fs antes da próxima tentativa...", delay
                    )
                    if delay > 0:
                        self._sleep_fn(delay)

        elapsed = time.monotonic() - start_time
        logger.error(
            "Falha definitiva ao baixar %s após %d tentativa(s): %s",
            label,
            max_retries,
            last_error,
        )
        return DownloadResult(
            success=False,
            file_path=last_dest_path,
            bytes_downloaded=0,
            expected_bytes=None,
            attempts=max_retries,
            elapsed_seconds=elapsed,
            skipped=False,
            error_message=last_error,
        )

    def _connect_and_transfer(
        self,
        remote_dir: str,
        destination_dir: Path,
        filename: str | None,
        target_year: int | None,
        preferred_extensions: tuple[str, ...],
    ) -> tuple[Path, int, int | None, bool]:
        """Executa uma tentativa única de conexão, descoberta (se necessária) e download."""
        ftp = self._ftp_factory()
        temp_path: Path | None = None
        try:
            ftp.encoding = self._ftp_config.encoding
            ftp.connect(
                host=self._ftp_config.host,
                port=self._ftp_config.port,
                timeout=self._ftp_config.timeout_seconds,
            )
            ftp.login(
                user=self._ftp_config.username,
                passwd=self._ftp_config.password,
            )
            ftp.set_pasv(self._ftp_config.passive_mode)
            self._change_directory(ftp, remote_dir)

            resolved_filename = filename
            if resolved_filename is None:
                if target_year is None:
                    raise ValueError(
                        "Informe filename ou target_year para localizar o arquivo remoto."
                    )
                remote_entries = ftp.nlst()
                resolved_filename = select_layout_filename(
                    remote_entries=remote_entries,
                    target_year=target_year,
                    preferred_extensions=preferred_extensions,
                )
                logger.info(
                    "Layout compatível com %d identificado no FTP: %s",
                    target_year,
                    resolved_filename,
                )

            dest_path = destination_dir / resolved_filename
            if (
                dest_path.exists()
                and dest_path.stat().st_size > 0
                and not self._overwrite_existing
            ):
                existing_size = dest_path.stat().st_size
                logger.info(
                    "Arquivo %s já existe (%d bytes) e overwrite_existing=False. "
                    "Download ignorado.",
                    dest_path,
                    existing_size,
                )
                return dest_path, existing_size, existing_size, True

            expected_bytes = self._get_remote_file_size(ftp, resolved_filename)
            temp_path = dest_path.with_name(f"{dest_path.name}.part")
            bytes_written = 0

            with temp_path.open("wb") as local_file:
                def _write_chunk(chunk: bytes) -> None:
                    nonlocal bytes_written
                    local_file.write(chunk)
                    bytes_written += len(chunk)

                ftp.retrbinary(
                    f"RETR {resolved_filename}",
                    _write_chunk,
                    blocksize=self._ftp_config.chunk_size_bytes,
                )

            if bytes_written <= 0:
                raise ValueError(
                    f"Arquivo baixado está vazio (0 bytes): {resolved_filename}"
                )

            if expected_bytes is not None and bytes_written != expected_bytes:
                raise ValueError(
                    "Integridade comprometida: tamanho baixado "
                    f"({bytes_written} bytes) difere do esperado ({expected_bytes} bytes)."
                )

            os.replace(temp_path, dest_path)
            return dest_path, bytes_written, expected_bytes, False
        except Exception:
            if temp_path is not None:
                self._cleanup_temp_file(temp_path)
            raise
        finally:
            self._close_ftp(ftp)

    @staticmethod
    def _normalize_text(value: str) -> str:
        """Remove acentos e normaliza para minúsculas para comparação tolerante."""
        decomposed = unicodedata.normalize("NFKD", value)
        return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()

    @classmethod
    def _change_directory(cls, ftp: ftplib.FTP, remote_dir: str) -> None:
        """Navega para o diretório remoto, com fallback tolerante a acentos no segmento final."""
        try:
            ftp.cwd(remote_dir)
            return
        except ftplib.error_perm:
            posix_path = PurePosixPath(remote_dir.rstrip("/"))
            parent = str(posix_path.parent)
            target_norm = cls._normalize_text(posix_path.name)
            if not target_norm or parent == str(posix_path):
                raise

            entries = ftp.nlst(parent)
            for entry in entries:
                entry_name = PurePosixPath(entry.rstrip("/")).name
                if cls._normalize_text(entry_name) == target_norm:
                    resolved = str(PurePosixPath(parent) / entry_name)
                    logger.info(
                        "Diretório '%s' resolvido no servidor como '%s'.",
                        remote_dir,
                        resolved,
                    )
                    ftp.cwd(resolved)
                    return
            raise

    @staticmethod
    def _get_remote_file_size(ftp: ftplib.FTP, filename: str) -> int | None:
        """Consulta o tamanho do arquivo remoto em modo binário, quando suportado."""
        try:
            ftp.voidcmd("TYPE I")
            return ftp.size(filename)
        except ftplib.all_errors:
            return None

    @staticmethod
    def _close_ftp(ftp: ftplib.FTP) -> None:
        """Encerra a sessão FTP de forma segura."""
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass

    @staticmethod
    def _cleanup_temp_file(temp_path: Path) -> None:
        """Remove arquivo parcial (.part) caso tenha sido criado."""
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError as exc:
            logger.debug("Não foi possível remover temporário %s: %s", temp_path, exc)
