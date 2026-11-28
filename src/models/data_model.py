"""Camada Model responsável pelo tratamento, limpeza econômica e engenharia de variáveis da RAIS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import py7zr

from src.utils.config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

ESSENTIAL_COLUMNS: tuple[str, ...] = (
    "vl_remun_media_nom",
    "idade",
    "grau_instr",
    "sexo_trab",
    "raca_cor",
    "cbo_ocupacao_2002",
    "clas_cnae_20",
    "tamestab",
    "vinculo_ativo_3112",
    "municipio",
)

DERIVED_COLUMNS: tuple[str, ...] = (
    "anos_estudo",
    "ln_salario",
    "experiencia",
    "experiencia_quad",
)

OUTPUT_COLUMNS: tuple[str, ...] = ESSENTIAL_COLUMNS + DERIVED_COLUMNS

_INVALID_TEXT_TOKENS = frozenset(
    {"", "-1", "{ñ class}", "{ñ class", "ñ class", "nan", "none", "null"}
)
_INVALID_CBO_TOKENS = _INVALID_TEXT_TOKENS | {"0000-1", "999999", "000000"}
_INVALID_CNAE_TOKENS = _INVALID_TEXT_TOKENS | {"99999", "00000"}
_INVALID_MUNICIPIO_TOKENS = _INVALID_TEXT_TOKENS | {"999999", "000000"}


@dataclass(frozen=True)
class CleaningReport:
    """Relatório de auditoria do pipeline de limpeza econômica."""

    source_path: Path
    output_path: Path
    raw_rows: int
    after_active_filter: int
    after_age_filter: int
    after_salary_filter: int
    final_rows: int
    clipped_experience_count: int
    elapsed_seconds: float

    @property
    def retention_rate(self) -> float:
        """Percentual de registros retidos após toda a limpeza."""
        if self.raw_rows == 0:
            return 0.0
        return (self.final_rows / self.raw_rows) * 100.0


class DataModel:
    """Executa leitura, limpeza, filtragem econômica e criação de variáveis Mincerianas."""

    def __init__(
        self,
        raw_data_dir: Path,
        processed_data_dir: Path,
        processing_config: ProcessingConfig | None = None,
    ) -> None:
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.config = processing_config or ProcessingConfig()

    @property
    def raw_archive_path(self) -> Path:
        return self.raw_data_dir / self.config.raw_archive_filename

    @property
    def processed_output_path(self) -> Path:
        return self.processed_data_dir / self.config.output_filename

    def raw_file_exists(self, filename: str | None = None) -> bool:
        """Verifica se o arquivo bruto esperado está disponível localmente."""
        target = self.raw_data_dir / (filename or self.config.raw_archive_filename)
        return target.exists() and target.stat().st_size > 0

    def load_processed_data(self, path: Path | None = None) -> pd.DataFrame:
        """Carrega a base já tratada em data/processed/ preservando códigos textuais."""
        target = Path(path) if path is not None else self.processed_output_path
        if not target.exists():
            raise FileNotFoundError(
                f"Base processada não encontrada: {target}. Execute o tratamento primeiro."
            )
        return pd.read_csv(
            target,
            dtype={
                "cbo_ocupacao_2002": str,
                "clas_cnae_20": str,
                "municipio": str,
            },
        )

    def process_rais_data(
        self,
        source_path: Path | None = None,
        output_path: Path | None = None,
    ) -> tuple[pd.DataFrame, CleaningReport]:
        """Descompacta (se .7z), limpa, filtra, cria variáveis e salva em data/processed/."""
        start_time = time.monotonic()
        resolved_source = Path(source_path) if source_path is not None else self.raw_archive_path
        resolved_output = Path(output_path) if output_path is not None else self.processed_output_path

        if not resolved_source.exists():
            raise FileNotFoundError(f"Arquivo de dados bruto não encontrado: {resolved_source}")

        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        resolved_output.parent.mkdir(parents=True, exist_ok=True)

        if resolved_source.suffix.lower() == ".7z":
            with tempfile.TemporaryDirectory() as tmp_dir:
                extracted_txt = self._extract_7z_text_file(resolved_source, Path(tmp_dir))
                cleaned_df, counters = self._process_text_file_in_chunks(extracted_txt)
        else:
            cleaned_df, counters = self._process_text_file_in_chunks(resolved_source)

        cleaned_df.to_csv(resolved_output, index=False, encoding="utf-8")
        elapsed = time.monotonic() - start_time

        report = CleaningReport(
            source_path=resolved_source,
            output_path=resolved_output,
            raw_rows=counters["raw_rows"],
            after_active_filter=counters["after_active_filter"],
            after_age_filter=counters["after_age_filter"],
            after_salary_filter=counters["after_salary_filter"],
            final_rows=len(cleaned_df),
            clipped_experience_count=counters["clipped_experience_count"],
            elapsed_seconds=elapsed,
        )
        logger.info(
            "Tratamento concluído em %.2fs: %d -> %d registros (%.2f%% retidos) salvos em %s",
            report.elapsed_seconds,
            report.raw_rows,
            report.final_rows,
            report.retention_rate,
            report.output_path,
        )
        return cleaned_df, report

    def _extract_7z_text_file(self, archive_path: Path, extract_dir: Path) -> Path:
        """Extrai o arquivo .txt/.csv contido no arquivo .7z para um diretório temporário."""
        logger.info("Extraindo %s para diretório temporário...", archive_path.name)
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            members = archive.getnames()
            if not members:
                raise ValueError(f"Arquivo compactado vazio: {archive_path}")
            archive.extractall(path=extract_dir)

        text_candidates = [
            extract_dir / name
            for name in members
            if (extract_dir / name).is_file()
            and Path(name).suffix.lower() in {".txt", ".csv"}
        ]
        if not text_candidates:
            raise FileNotFoundError(
                f"Nenhum arquivo .txt/.csv encontrado dentro de {archive_path}."
            )
        return text_candidates[0]

    def _process_text_file_in_chunks(
        self, text_path: Path
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Lê a base bruta em chunks para eficiência de memória e aplica todas as regras."""
        usecols = list(self.config.column_mapping.keys())
        counters = {
            "raw_rows": 0,
            "after_active_filter": 0,
            "after_age_filter": 0,
            "after_salary_filter": 0,
            "clipped_experience_count": 0,
        }
        cleaned_chunks: list[pd.DataFrame] = []

        reader = pd.read_csv(
            text_path,
            sep=self.config.delimiter,
            encoding=self.config.raw_encoding,
            usecols=usecols,
            dtype=str,
            chunksize=self.config.chunksize,
            low_memory=False,
        )

        for chunk in reader:
            cleaned_chunk, chunk_counts = self.clean_and_transform_chunk(chunk)
            for key, value in chunk_counts.items():
                counters[key] += value
            if not cleaned_chunk.empty:
                cleaned_chunks.append(cleaned_chunk)

        if cleaned_chunks:
            result_df = pd.concat(cleaned_chunks, ignore_index=True)
        else:
            result_df = pd.DataFrame(columns=list(OUTPUT_COLUMNS))

        return result_df, counters

    def clean_and_transform_chunk(
        self, raw_chunk: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Aplica renomeação, filtros econômicos, limpeza de nulos/ignorados e engenharia de variáveis."""
        df = raw_chunk.rename(columns=self.config.column_mapping).copy()
        raw_rows = len(df)

        # Normaliza espaços em branco em todas as colunas textuais
        for col in ESSENTIAL_COLUMNS:
            df[col] = df[col].astype(str).str.strip()

        # Conversões numéricas
        df["vinculo_ativo_3112"] = pd.to_numeric(df["vinculo_ativo_3112"], errors="coerce")
        df["idade"] = pd.to_numeric(df["idade"], errors="coerce")
        df["vl_remun_media_nom"] = pd.to_numeric(
            df["vl_remun_media_nom"].str.replace(self.config.decimal, ".", regex=False),
            errors="coerce",
        )
        df["grau_instr"] = pd.to_numeric(df["grau_instr"], errors="coerce")
        df["sexo_trab"] = pd.to_numeric(df["sexo_trab"], errors="coerce")
        df["raca_cor"] = pd.to_numeric(df["raca_cor"], errors="coerce")
        df["tamestab"] = pd.to_numeric(df["tamestab"], errors="coerce")

        # 1. Filtro de vínculos ativos em 31/12
        df = df[df["vinculo_ativo_3112"] == self.config.active_bond_value]
        after_active = len(df)

        # 2. Filtro de faixa etária (18 a 65 anos)
        df = df[
            (df["idade"] >= self.config.min_age)
            & (df["idade"] <= self.config.max_age)
        ]
        after_age = len(df)

        # 3. Filtro de piso salarial (>= 1 salário mínimo vigente em 2017: R$ 937,00)
        df = df[df["vl_remun_media_nom"] >= self.config.min_salary]
        after_salary = len(df)

        # 4. Limpeza de códigos inválidos/ignorados e valores ausentes
        valid_graus = set(self.config.anos_estudo_map.keys())
        valid_tamestab = {
            code for codes in self.config.tamestab_groups.values() for code in codes
        }
        valid_races = {1, 2, 4, 6, 8}
        if not self.config.drop_unidentified_race:
            valid_races.add(9)

        cbo_lower = df["cbo_ocupacao_2002"].str.lower()
        cnae_lower = df["clas_cnae_20"].str.lower()
        mun_lower = df["municipio"].str.lower()

        valid_mask = (
            df["grau_instr"].isin(valid_graus)
            & df["sexo_trab"].isin({1, 2})
            & df["raca_cor"].isin(valid_races)
            & df["tamestab"].isin(valid_tamestab)
            & (~cbo_lower.isin(_INVALID_CBO_TOKENS))
            & (~cnae_lower.isin(_INVALID_CNAE_TOKENS))
            & (~mun_lower.isin(_INVALID_MUNICIPIO_TOKENS))
            & df["vl_remun_media_nom"].notna()
            & df["idade"].notna()
        )
        df = df.loc[valid_mask].copy()

        if df.empty:
            return pd.DataFrame(columns=list(OUTPUT_COLUMNS)), {
                "raw_rows": raw_rows,
                "after_active_filter": after_active,
                "after_age_filter": after_age,
                "after_salary_filter": after_salary,
                "clipped_experience_count": 0,
            }

        # Tipos inteiros limpos
        df["idade"] = df["idade"].astype("int16")
        df["grau_instr"] = df["grau_instr"].astype("int8")
        df["sexo_trab"] = df["sexo_trab"].astype("int8")
        df["raca_cor"] = df["raca_cor"].astype("int8")
        df["tamestab"] = df["tamestab"].astype("int8")
        df["vinculo_ativo_3112"] = df["vinculo_ativo_3112"].astype("int8")
        df["vl_remun_media_nom"] = df["vl_remun_media_nom"].astype("float64")

        # 5. Engenharia de variáveis Mincerianas
        df["anos_estudo"] = df["grau_instr"].map(self.config.anos_estudo_map).astype("int8")
        df["ln_salario"] = np.log(df["vl_remun_media_nom"])

        raw_exp = df["idade"].astype("int32") - df["anos_estudo"].astype("int32") - 6
        clipped_count = int((raw_exp < 0).sum()) if self.config.clip_negative_experience else 0
        if self.config.clip_negative_experience:
            df["experiencia"] = np.maximum(0, raw_exp).astype("int16")
        else:
            df["experiencia"] = raw_exp.astype("int16")

        df["experiencia_quad"] = (df["experiencia"].astype("int32") ** 2).astype("int32")

        return df[list(OUTPUT_COLUMNS)].reset_index(drop=True), {
            "raw_rows": raw_rows,
            "after_active_filter": after_active,
            "after_age_filter": after_age,
            "after_salary_filter": after_salary,
            "clipped_experience_count": clipped_count,
        }
