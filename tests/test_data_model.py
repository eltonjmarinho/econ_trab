"""Testes unitários para DataModel (limpeza econômica e engenharia de variáveis)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.models.data_model import DataModel, OUTPUT_COLUMNS
from src.utils.config import ProcessingConfig, load_config


def _sample_raw_csv_content() -> str:
    header = ";".join(
        [
            "Vl Remun Média Nom",
            "Idade",
            "Escolaridade após 2005",
            "Sexo Trabalhador",
            "Raça Cor",
            "CBO Ocupação 2002",
            "CNAE 2.0 Classe",
            "Tamanho Estabelecimento",
            "Vínculo Ativo 31/12",
            "Município",
            "Coluna Extra Ignorada",
        ]
    )
    rows = [
        # 1. Válido: ativo, 30 anos, superior completo (16 anos estudo) -> exp = 30-16-6 = 8
        "0000002500,50;  30;  09;  01;  02; 212405; 62015;  05; 1; 250750; foo",
        # 2. Válido: jovem 20 anos com superior completo -> exp bruta -2 -> truncada em 0
        "0000000937,00;  20;  09;  02;  09; 411010; 47113;  02; 1; 250400; bar",
        # 3. Descartado: vínculo inativo (0)
        "0000003000,00;  35;  07;  01;  08; 517420; 41204;  06; 0; 250750; baz",
        # 4. Descartado: idade fora de [18, 65] (17 anos)
        "0000001200,00;  17;  06;  01;  08; 517420; 41204;  06; 1; 250750; baz",
        # 5. Descartado: salário abaixo de R$ 937,00
        "0000000936,99;  28;  07;  02;  08; 517420; 41204;  06; 1; 250750; baz",
        # 6. Descartado: grau_instr ignorado (-1)
        "0000001500,00;  40;  -1;  01;  02; 517420; 41204;  07; 1; 250750; baz",
        # 7. Descartado: CBO inválido ({ñ class})
        "0000001500,00;  40;  07;  01;  02; {ñ class}; 41204;  07; 1; 250750; baz",
        # 8. Descartado: tamestab == 1 (ZERO empregados)
        "0000001500,00;  40;  07;  01;  02; 517420; 41204;  01; 1; 250750; baz",
    ]
    return "\n".join([header, *rows]) + "\n"


class TestDataModel(unittest.TestCase):
    """Valida leitura, filtros econômicos, limpeza de nulos/ignorados e variáveis Mincerianas."""

    def test_load_config_reads_processing_and_eda_sections(self) -> None:
        config = load_config()
        self.assertEqual(config.processing.min_age, 18)
        self.assertEqual(config.processing.max_age, 65)
        self.assertAlmostEqual(config.processing.min_salary, 937.0)
        self.assertTrue(config.processing.clip_negative_experience)
        self.assertFalse(config.processing.drop_unidentified_race)
        self.assertEqual(
            config.eda.summary_csv_filename,
            "resumo_estatistico_sexo_escolaridade.csv",
        )

    def test_process_rais_data_applies_filters_cleaning_and_mincer_vars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            raw_dir = root / "raw"
            processed_dir = root / "processed"
            raw_dir.mkdir()
            raw_file = raw_dir / "PB2017_sample.txt"
            raw_file.write_text(_sample_raw_csv_content(), encoding="latin-1")

            model = DataModel(
                raw_data_dir=raw_dir,
                processed_data_dir=processed_dir,
                processing_config=ProcessingConfig(
                    raw_archive_filename="PB2017_sample.txt",
                    chunksize=3,
                ),
            )

            cleaned_df, report = model.process_rais_data()

            self.assertEqual(report.raw_rows, 8)
            self.assertEqual(report.after_active_filter, 7)
            self.assertEqual(report.after_age_filter, 6)
            self.assertEqual(report.after_salary_filter, 5)
            self.assertEqual(report.final_rows, 2)
            self.assertEqual(report.clipped_experience_count, 1)
            self.assertTrue(report.output_path.exists())
            self.assertEqual(tuple(cleaned_df.columns), OUTPUT_COLUMNS)

            # Linha 1: 30 anos, superior completo (16) -> exp = 8, exp_quad = 64
            row0 = cleaned_df.iloc[0]
            self.assertAlmostEqual(row0["vl_remun_media_nom"], 2500.50, places=2)
            self.assertAlmostEqual(row0["ln_salario"], math.log(2500.50), places=6)
            self.assertEqual(row0["anos_estudo"], 16)
            self.assertEqual(row0["experiencia"], 8)
            self.assertEqual(row0["experiencia_quad"], 64)
            self.assertEqual(row0["cbo_ocupacao_2002"], "212405")
            self.assertEqual(row0["clas_cnae_20"], "62015")
            self.assertEqual(row0["municipio"], "250750")

            # Linha 2: 20 anos, superior completo (16) -> exp truncada em 0
            row1 = cleaned_df.iloc[1]
            self.assertAlmostEqual(row1["vl_remun_media_nom"], 937.00, places=2)
            self.assertEqual(row1["experiencia"], 0)
            self.assertEqual(row1["experiencia_quad"], 0)
            self.assertEqual(row1["raca_cor"], 9)

            # Recarregamento preserva colunas e tipos textuais
            reloaded = model.load_processed_data()
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(reloaded.iloc[0]["cbo_ocupacao_2002"], "212405")


if __name__ == "__main__":
    unittest.main()
