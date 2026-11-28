"""Carregamento e validação das configurações do projeto."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.json"

DEFAULT_COLUMN_MAPPING: dict[str, str] = {
    "Vl Remun Média Nom": "vl_remun_media_nom",
    "Idade": "idade",
    "Escolaridade após 2005": "grau_instr",
    "Sexo Trabalhador": "sexo_trab",
    "Raça Cor": "raca_cor",
    "CBO Ocupação 2002": "cbo_ocupacao_2002",
    "CNAE 2.0 Classe": "clas_cnae_20",
    "Tamanho Estabelecimento": "tamestab",
    "Vínculo Ativo 31/12": "vinculo_ativo_3112",
    "Município": "municipio",
}

DEFAULT_ANOS_ESTUDO_MAP: dict[int, int] = {
    1: 0,
    2: 3,
    3: 5,
    4: 7,
    5: 9,
    6: 10,
    7: 12,
    8: 14,
    9: 16,
    10: 18,
    11: 20,
}

DEFAULT_TAMESTAB_GROUPS: dict[str, tuple[int, ...]] = {
    "Micro": (2, 3, 4),
    "Pequena": (5, 6),
    "Média": (7, 8),
    "Grande": (9, 10),
}


@dataclass(frozen=True)
class FtpConfig:
    """Parâmetros de conexão e retry para download via FTP."""

    host: str
    port: int
    remote_dir: str
    filename: str
    username: str
    password: str
    passive_mode: bool
    timeout_seconds: int
    max_retries: int
    retry_delay_seconds: float
    backoff_factor: float
    chunk_size_bytes: int
    encoding: str = "latin-1"

    def validate(self) -> None:
        if not self.host.strip():
            raise ValueError("ftp.host não pode ser vazio.")
        if self.port <= 0 or self.port > 65535:
            raise ValueError("ftp.port deve estar entre 1 e 65535.")
        if not self.remote_dir.strip():
            raise ValueError("ftp.remote_dir não pode ser vazio.")
        if not self.filename.strip():
            raise ValueError("ftp.filename não pode ser vazio.")
        if self.timeout_seconds <= 0:
            raise ValueError("ftp.timeout_seconds deve ser maior que zero.")
        if self.max_retries < 1:
            raise ValueError("ftp.max_retries deve ser pelo menos 1.")
        if self.retry_delay_seconds < 0:
            raise ValueError("ftp.retry_delay_seconds não pode ser negativo.")
        if self.backoff_factor < 1.0:
            raise ValueError("ftp.backoff_factor deve ser >= 1.0.")
        if self.chunk_size_bytes <= 0:
            raise ValueError("ftp.chunk_size_bytes deve ser maior que zero.")


@dataclass(frozen=True)
class LayoutConfig:
    """Parâmetros para descoberta e download do layout oficial da RAIS."""

    remote_dir: str
    target_year: int
    filename: str | None = None
    preferred_extensions: tuple[str, ...] = (".xlsx", ".xls", ".csv", ".pdf", ".7z")

    def validate(self) -> None:
        if not self.remote_dir.strip():
            raise ValueError("layout.remote_dir não pode ser vazio.")
        if self.target_year < 1975 or self.target_year > 2100:
            raise ValueError("layout.target_year deve ser um ano válido.")
        if self.filename is not None and not self.filename.strip():
            raise ValueError("layout.filename não pode ser uma string vazia.")


@dataclass(frozen=True)
class ProcessingConfig:
    """Parâmetros de leitura, limpeza econômica e engenharia de variáveis."""

    raw_archive_filename: str = "PB2017.7z"
    raw_encoding: str = "latin-1"
    delimiter: str = ";"
    decimal: str = ","
    chunksize: int = 100_000
    output_filename: str = "rais_pb_2017_processed.csv"
    active_bond_value: int = 1
    min_age: int = 18
    max_age: int = 65
    min_salary: float = 937.0
    clip_negative_experience: bool = True
    drop_unidentified_race: bool = False
    column_mapping: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_COLUMN_MAPPING)
    )
    anos_estudo_map: dict[int, int] = field(
        default_factory=lambda: dict(DEFAULT_ANOS_ESTUDO_MAP)
    )
    tamestab_groups: dict[str, tuple[int, ...]] = field(
        default_factory=lambda: dict(DEFAULT_TAMESTAB_GROUPS)
    )

    def validate(self) -> None:
        if not self.raw_archive_filename.strip():
            raise ValueError("processing.raw_archive_filename não pode ser vazio.")
        if not self.output_filename.strip():
            raise ValueError("processing.output_filename não pode ser vazio.")
        if self.chunksize <= 0:
            raise ValueError("processing.chunksize deve ser maior que zero.")
        if self.min_age < 0 or self.max_age < self.min_age:
            raise ValueError("processing.min_age/max_age inválidos.")
        if self.min_salary <= 0:
            raise ValueError("processing.min_salary deve ser maior que zero.")
        if not self.column_mapping:
            raise ValueError("processing.column_mapping não pode ser vazio.")
        if not self.anos_estudo_map:
            raise ValueError("processing.anos_estudo_map não pode ser vazio.")
        if not self.tamestab_groups:
            raise ValueError("processing.tamestab_groups não pode ser vazio.")


@dataclass(frozen=True)
class EdaConfig:
    """Parâmetros de saída da análise exploratória (CSV, TEX e gráficos/tabelas PDF)."""

    summary_csv_filename: str = "resumo_estatistico_sexo_escolaridade.csv"
    summary_tex_filename: str = "resumo_estatistico_sexo_escolaridade.tex"
    summary_pdf_filename: str = "resumo_estatistico_sexo_escolaridade.pdf"
    firm_size_plot_filename: str = "distribuicao_ln_salario_porte_empresa.pdf"
    age_earnings_plot_filename: str = "perfil_idade_rendimento_escolaridade.pdf"
    min_age_group_count: int = 10

    def validate(self) -> None:
        if not self.summary_csv_filename.endswith(".csv"):
            raise ValueError("eda.summary_csv_filename deve terminar com .csv.")
        if not self.summary_tex_filename.endswith(".tex"):
            raise ValueError("eda.summary_tex_filename deve terminar com .tex.")
        if not self.summary_pdf_filename.endswith(".pdf"):
            raise ValueError("eda.summary_pdf_filename deve terminar com .pdf.")
        if not self.firm_size_plot_filename.endswith(".pdf"):
            raise ValueError("eda.firm_size_plot_filename deve terminar com .pdf.")
        if not self.age_earnings_plot_filename.endswith(".pdf"):
            raise ValueError("eda.age_earnings_plot_filename deve terminar com .pdf.")
        if self.min_age_group_count < 1:
            raise ValueError("eda.min_age_group_count deve ser >= 1.")


@dataclass(frozen=True)
class EconometricsConfig:
    """Parâmetros de estimação econométrica progressiva e exportação de resultados."""

    cluster_col: str = "municipio"
    confidence_level: float = 0.95
    results_csv_filename: str = "resultados_regressoes_progressivas.csv"
    comparison_md_filename: str = "tabela_comparativa_modelos.md"
    comparison_tex_filename: str = "tabela_comparativa_modelos.tex"
    comparison_pdf_filename: str = "tabela_comparativa_modelos.pdf"
    forest_plot_pdf_filename: str = "forest_plot_genero_raca_efeitos_fixos.pdf"

    def validate(self) -> None:
        if not self.cluster_col.strip():
            raise ValueError("econometrics.cluster_col não pode ser vazio.")
        if not (0.5 < self.confidence_level < 1.0):
            raise ValueError("econometrics.confidence_level deve estar entre 0.5 e 1.0.")
        if not self.results_csv_filename.endswith(".csv"):
            raise ValueError("econometrics.results_csv_filename deve terminar com .csv.")
        if not self.comparison_md_filename.endswith(".md"):
            raise ValueError("econometrics.comparison_md_filename deve terminar com .md.")
        if not self.comparison_tex_filename.endswith(".tex"):
            raise ValueError("econometrics.comparison_tex_filename deve terminar com .tex.")
        if not self.comparison_pdf_filename.endswith(".pdf"):
            raise ValueError("econometrics.comparison_pdf_filename deve terminar com .pdf.")
        if not self.forest_plot_pdf_filename.endswith(".pdf"):
            raise ValueError("econometrics.forest_plot_pdf_filename deve terminar com .pdf.")


@dataclass(frozen=True)
class PathsConfig:
    """Diretórios locais utilizados no pipeline de dados."""

    raw_data_dir: Path
    layouts_dir: Path
    processed_data_dir: Path
    outputs_dir: Path


@dataclass(frozen=True)
class DownloadConfig:
    """Políticas de persistência local do download."""

    overwrite_existing: bool


@dataclass(frozen=True)
class LoggingConfig:
    """Configuração de logging da aplicação."""

    level: str


@dataclass(frozen=True)
class AppConfig:
    """Configuração consolidada da aplicação."""

    ftp: FtpConfig
    layout: LayoutConfig
    paths: PathsConfig
    download: DownloadConfig
    logging: LoggingConfig
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    eda: EdaConfig = field(default_factory=EdaConfig)
    econometrics: EconometricsConfig = field(default_factory=EconometricsConfig)


def _resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (base_dir / path)


def _get_env_bool(env_name: str, default: bool) -> bool:
    raw = os.getenv(env_name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def load_config(
    config_path: Path | str | None = None,
    base_dir: Path | None = None,
) -> AppConfig:
    """Carrega e valida as configurações a partir de config/settings.json."""
    resolved_base = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    resolved_config_path = (
        Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    )

    if not resolved_config_path.exists():
        raise FileNotFoundError(
            f"Arquivo de configuração não encontrado: {resolved_config_path}"
        )

    with resolved_config_path.open("r", encoding="utf-8") as fp:
        raw: dict[str, Any] = json.load(fp)

    ftp_raw = raw["ftp"]
    layout_raw = raw.get("layout", {})
    processing_raw = raw.get("processing", {})
    eda_raw = raw.get("eda", {})
    econ_raw = raw.get("econometrics", {})
    paths_raw = raw["paths"]
    download_raw = raw.get("download", {})
    logging_raw = raw.get("logging", {})

    ftp_config = FtpConfig(
        host=os.getenv("RAIS_FTP_HOST", str(ftp_raw["host"])),
        port=int(os.getenv("RAIS_FTP_PORT", str(ftp_raw.get("port", 21)))),
        remote_dir=os.getenv("RAIS_FTP_REMOTE_DIR", str(ftp_raw["remote_dir"])),
        filename=os.getenv("RAIS_FTP_FILENAME", str(ftp_raw["filename"])),
        username=os.getenv("RAIS_FTP_USERNAME", str(ftp_raw.get("username", "anonymous"))),
        password=os.getenv("RAIS_FTP_PASSWORD", str(ftp_raw.get("password", ""))),
        passive_mode=_get_env_bool(
            "RAIS_FTP_PASSIVE_MODE", bool(ftp_raw.get("passive_mode", True))
        ),
        timeout_seconds=int(
            os.getenv("RAIS_FTP_TIMEOUT", str(ftp_raw.get("timeout_seconds", 60)))
        ),
        max_retries=int(
            os.getenv("RAIS_FTP_MAX_RETRIES", str(ftp_raw.get("max_retries", 3)))
        ),
        retry_delay_seconds=float(
            os.getenv(
                "RAIS_FTP_RETRY_DELAY",
                str(ftp_raw.get("retry_delay_seconds", 5.0)),
            )
        ),
        backoff_factor=float(
            os.getenv(
                "RAIS_FTP_BACKOFF_FACTOR",
                str(ftp_raw.get("backoff_factor", 2.0)),
            )
        ),
        chunk_size_bytes=int(
            os.getenv(
                "RAIS_FTP_CHUNK_SIZE",
                str(ftp_raw.get("chunk_size_bytes", 65536)),
            )
        ),
        encoding=os.getenv("RAIS_FTP_ENCODING", str(ftp_raw.get("encoding", "latin-1"))),
    )
    ftp_config.validate()

    preferred_exts_raw = layout_raw.get(
        "preferred_extensions", [".xlsx", ".xls", ".csv", ".pdf", ".7z"]
    )
    layout_filename_env = os.getenv("RAIS_LAYOUT_FILENAME")
    layout_filename = (
        _normalize_optional_str(layout_filename_env)
        if layout_filename_env is not None
        else _normalize_optional_str(layout_raw.get("filename"))
    )

    layout_config = LayoutConfig(
        remote_dir=os.getenv(
            "RAIS_LAYOUT_REMOTE_DIR",
            str(layout_raw.get("remote_dir", "/pdet/microdados/RAIS/Layouts/vínculos/")),
        ),
        target_year=int(
            os.getenv("RAIS_LAYOUT_YEAR", str(layout_raw.get("target_year", 2017)))
        ),
        filename=layout_filename,
        preferred_extensions=tuple(str(ext).lower() for ext in preferred_exts_raw),
    )
    layout_config.validate()

    column_mapping_raw = processing_raw.get("column_mapping", DEFAULT_COLUMN_MAPPING)
    anos_estudo_raw = processing_raw.get("anos_estudo_map", DEFAULT_ANOS_ESTUDO_MAP)
    tamestab_groups_raw = processing_raw.get("tamestab_groups", DEFAULT_TAMESTAB_GROUPS)

    processing_config = ProcessingConfig(
        raw_archive_filename=str(
            processing_raw.get("raw_archive_filename", ftp_config.filename)
        ),
        raw_encoding=str(processing_raw.get("raw_encoding", "latin-1")),
        delimiter=str(processing_raw.get("delimiter", ";")),
        decimal=str(processing_raw.get("decimal", ",")),
        chunksize=int(processing_raw.get("chunksize", 100_000)),
        output_filename=str(
            processing_raw.get("output_filename", "rais_pb_2017_processed.csv")
        ),
        active_bond_value=int(processing_raw.get("active_bond_value", 1)),
        min_age=int(processing_raw.get("min_age", 18)),
        max_age=int(processing_raw.get("max_age", 65)),
        min_salary=float(processing_raw.get("min_salary", 937.0)),
        clip_negative_experience=bool(
            processing_raw.get("clip_negative_experience", True)
        ),
        drop_unidentified_race=bool(
            processing_raw.get("drop_unidentified_race", False)
        ),
        column_mapping={str(k): str(v) for k, v in column_mapping_raw.items()},
        anos_estudo_map={int(k): int(v) for k, v in anos_estudo_raw.items()},
        tamestab_groups={
            str(k): tuple(int(code) for code in codes)
            for k, codes in tamestab_groups_raw.items()
        },
    )
    processing_config.validate()

    eda_config = EdaConfig(
        summary_csv_filename=str(
            eda_raw.get(
                "summary_csv_filename", "resumo_estatistico_sexo_escolaridade.csv"
            )
        ),
        summary_tex_filename=str(
            eda_raw.get(
                "summary_tex_filename", "resumo_estatistico_sexo_escolaridade.tex"
            )
        ),
        summary_pdf_filename=str(
            eda_raw.get(
                "summary_pdf_filename", "resumo_estatistico_sexo_escolaridade.pdf"
            )
        ),
        firm_size_plot_filename=str(
            eda_raw.get(
                "firm_size_plot_filename",
                "distribuicao_ln_salario_porte_empresa.pdf",
            )
        ),
        age_earnings_plot_filename=str(
            eda_raw.get(
                "age_earnings_plot_filename",
                "perfil_idade_rendimento_escolaridade.pdf",
            )
        ),
        min_age_group_count=int(eda_raw.get("min_age_group_count", 10)),
    )
    eda_config.validate()

    econometrics_config = EconometricsConfig(
        cluster_col=str(econ_raw.get("cluster_col", "municipio")),
        confidence_level=float(econ_raw.get("confidence_level", 0.95)),
        results_csv_filename=str(
            econ_raw.get(
                "results_csv_filename", "resultados_regressoes_progressivas.csv"
            )
        ),
        comparison_md_filename=str(
            econ_raw.get("comparison_md_filename", "tabela_comparativa_modelos.md")
        ),
        comparison_tex_filename=str(
            econ_raw.get("comparison_tex_filename", "tabela_comparativa_modelos.tex")
        ),
        comparison_pdf_filename=str(
            econ_raw.get("comparison_pdf_filename", "tabela_comparativa_modelos.pdf")
        ),
        forest_plot_pdf_filename=str(
            econ_raw.get(
                "forest_plot_pdf_filename",
                "forest_plot_genero_raca_efeitos_fixos.pdf",
            )
        ),
    )
    econometrics_config.validate()

    paths_config = PathsConfig(
        raw_data_dir=_resolve_path(str(paths_raw["raw_data_dir"]), resolved_base),
        layouts_dir=_resolve_path(
            str(paths_raw.get("layouts_dir", "data/raw/layouts")), resolved_base
        ),
        processed_data_dir=_resolve_path(
            str(paths_raw["processed_data_dir"]), resolved_base
        ),
        outputs_dir=_resolve_path(str(paths_raw["outputs_dir"]), resolved_base),
    )

    download_config = DownloadConfig(
        overwrite_existing=_get_env_bool(
            "RAIS_OVERWRITE_EXISTING",
            bool(download_raw.get("overwrite_existing", False)),
        )
    )

    logging_config = LoggingConfig(
        level=os.getenv("RAIS_LOG_LEVEL", str(logging_raw.get("level", "INFO"))).upper()
    )

    return AppConfig(
        ftp=ftp_config,
        layout=layout_config,
        processing=processing_config,
        eda=eda_config,
        econometrics=econometrics_config,
        paths=paths_config,
        download=download_config,
        logging=logging_config,
    )
