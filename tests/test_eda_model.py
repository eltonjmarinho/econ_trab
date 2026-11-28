"""Testes unitários para EdaModel (agregações) e EdaView (CSV + gráficos vetoriais PDF)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.models.eda_model import EdaModel
from src.utils.config import EdaConfig, ProcessingConfig
from src.views.eda_view import EdaView


def _make_processed_sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for sexo in (1, 2):
        for grau, base_sal in ((5, 1100.0), (7, 1500.0), (9, 3200.0)):
            for idade in (22, 30, 40, 50):
                for _ in range(5):
                    tam = int(rng.choice([2, 5, 7, 9]))
                    sal = base_sal * (1.0 + 0.015 * (idade - 18)) * (1.0 + 0.05 * tam)
                    anos_est = {5: 9, 7: 12, 9: 16}[grau]
                    exp = max(0, idade - anos_est - 6)
                    rows.append(
                        {
                            "vl_remun_media_nom": round(sal, 2),
                            "idade": idade,
                            "grau_instr": grau,
                            "sexo_trab": sexo,
                            "raca_cor": 2,
                            "cbo_ocupacao_2002": "411010",
                            "clas_cnae_20": "47113",
                            "tamestab": tam,
                            "vinculo_ativo_3112": 1,
                            "anos_estudo": anos_est,
                            "ln_salario": float(np.log(sal)),
                            "experiencia": exp,
                            "experiencia_quad": exp * exp,
                        }
                    )
    return pd.DataFrame(rows)


class TestEdaModelAndView(unittest.TestCase):
    """Valida tabela resumo estatístico e geração dos artefatos CSV e PDF."""

    def test_eda_model_and_view_generate_csv_and_vector_pdfs(self) -> None:
        df = _make_processed_sample_df()
        eda_config = EdaConfig(min_age_group_count=2)
        eda_model = EdaModel(
            processing_config=ProcessingConfig(),
            eda_config=eda_config,
        )
        bundle = eda_model.build_eda_bundle(df)

        # Verifica tabela resumo por sexo x instrução (2 sexos x 3 graus = 6 linhas)
        summary = bundle.summary_by_sex_education
        self.assertEqual(len(summary), 6)
        self.assertIn("remun_media", summary.columns)
        self.assertIn("remun_desvio_padrao", summary.columns)
        self.assertIn("remun_mediana", summary.columns)
        self.assertIn("ln_salario_media", summary.columns)

        # Verifica coerência econômica: superior > médio > fundamental
        masc = summary[summary["sexo_trab"] == 1].set_index("grau_instr")
        self.assertGreater(masc.loc[9, "remun_media"], masc.loc[7, "remun_media"])
        self.assertGreater(masc.loc[7, "remun_media"], masc.loc[5, "remun_media"])

        # Verifica faixas de porte
        self.assertEqual(
            bundle.firm_size_order, ("Micro", "Pequena", "Média", "Grande")
        )
        self.assertEqual(len(bundle.firm_size_stats), 4)

        # Renderiza CSV e gráficos PDF vetoriais via EdaView
        with tempfile.TemporaryDirectory() as tmp_dir:
            view = EdaView(outputs_dir=Path(tmp_dir), eda_config=eda_config)
            outputs = view.render_all(bundle)

            self.assertTrue(outputs.summary_csv_path.exists())
            self.assertIsNotNone(outputs.summary_tex_path)
            self.assertIsNotNone(outputs.summary_pdf_path)
            self.assertTrue(outputs.summary_tex_path.exists())
            self.assertTrue(outputs.summary_pdf_path.exists())
            self.assertTrue(outputs.firm_size_pdf_path.exists())
            self.assertTrue(outputs.age_earnings_pdf_path.exists())

            tex_text = outputs.summary_tex_path.read_text(encoding="utf-8")
            self.assertIn(r"\begin{table}", tex_text)
            self.assertIn(r"\toprule", tex_text)
            self.assertIn(r"\bottomrule", tex_text)

            # Confirma cabeçalho PDF válido nos gráficos e tabela vetoriais
            self.assertTrue(
                outputs.summary_pdf_path.read_bytes().startswith(b"%PDF-")
            )
            self.assertTrue(
                outputs.firm_size_pdf_path.read_bytes().startswith(b"%PDF-")
            )
            self.assertTrue(
                outputs.age_earnings_pdf_path.read_bytes().startswith(b"%PDF-")
            )

            # Confirma leitura do CSV exportado
            exported = pd.read_csv(outputs.summary_csv_path)
            self.assertEqual(len(exported), 6)


if __name__ == "__main__":
    unittest.main()
