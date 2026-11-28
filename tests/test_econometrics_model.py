"""Testes unitários para EconometricsModel (pyfixest) e EconometricsView (CSV, MD e Forest Plot PDF)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.models.econometrics_model import EconometricsModel
from src.utils.config import EconometricsConfig, ProcessingConfig
from src.views.econometrics_view import EconometricsView


def _make_synthetic_ovb_dataset(n: int = 1200) -> pd.DataFrame:
    """Gera base sintética com segregação ocupacional/setorial para testar OVB."""
    rng = np.random.default_rng(123)
    municipios = [f"250{100 + i}" for i in range(15)]
    mun = rng.choice(municipios, size=n)

    sexo = rng.choice([1, 2], size=n, p=[0.55, 0.45])
    raca = rng.choice([2, 4, 8, 6, 1, 9], size=n, p=[0.30, 0.10, 0.45, 0.03, 0.02, 0.10])
    anos_estudo = rng.choice([9, 12, 16, 18], size=n, p=[0.20, 0.45, 0.30, 0.05])
    experiencia = rng.integers(1, 35, size=n)
    experiencia_quad = experiencia ** 2
    tamestab = rng.choice([2, 5, 7, 9], size=n)

    # Segregação ocupacional: mulheres com maior probabilidade de grupo 4/5 (menor prêmio)
    cbo_group = np.where(
        sexo == 2,
        rng.choice(["2", "4", "5"], size=n, p=[0.20, 0.45, 0.35]),
        rng.choice(["1", "2", "7"], size=n, p=[0.35, 0.35, 0.30]),
    )
    cbo_full = [f"{g}12345" for g in cbo_group]

    cnae_div = rng.choice(["47", "62", "84", "10"], size=n)
    cnae_full = [f"{d}100" for d in cnae_div]

    occ_effect = np.array([{"1": 0.45, "2": 0.30, "4": 0.05, "5": -0.10, "7": 0.10}[g] for g in cbo_group])
    sec_effect = np.array([{"47": 0.0, "62": 0.35, "84": 0.25, "10": 0.10}[d] for d in cnae_div])
    firm_effect = np.where(tamestab >= 9, 0.20, np.where(tamestab >= 7, 0.12, np.where(tamestab >= 5, 0.05, 0.0)))

    # Efeito verdadeiro de gênero = -0.12; raça preta = -0.08; parda = -0.06
    ln_sal = (
        6.50
        + 0.08 * anos_estudo
        + 0.025 * experiencia
        - 0.0003 * experiencia_quad
        - 0.12 * (sexo == 2)
        - 0.08 * (raca == 4)
        - 0.06 * (raca == 8)
        + firm_effect
        + occ_effect
        + sec_effect
        + rng.normal(0.0, 0.12, size=n)
    )

    return pd.DataFrame(
        {
            "vl_remun_media_nom": np.exp(ln_sal),
            "idade": np.clip(experiencia + anos_estudo + 6, 18, 65),
            "grau_instr": np.where(anos_estudo == 9, 5, np.where(anos_estudo == 12, 7, np.where(anos_estudo == 16, 9, 10))),
            "sexo_trab": sexo,
            "raca_cor": raca,
            "cbo_ocupacao_2002": cbo_full,
            "clas_cnae_20": cnae_full,
            "tamestab": tamestab,
            "vinculo_ativo_3112": 1,
            "municipio": mun,
            "anos_estudo": anos_estudo,
            "ln_salario": ln_sal,
            "experiencia": experiencia,
            "experiencia_quad": experiencia_quad,
        }
    )


class TestEconometricsModelAndView(unittest.TestCase):
    """Valida estimação progressiva M1/M2/M3, redução de OVB e exportação de artefatos."""

    def test_progressive_models_and_forest_plot_generation(self) -> None:
        df = _make_synthetic_ovb_dataset()
        model = EconometricsModel(
            processing_config=ProcessingConfig(),
            econometrics_config=EconometricsConfig(),
        )
        bundle = model.run_progressive_models(df)

        self.assertEqual(len(bundle.model_metrics), 3)
        self.assertEqual([m.model_id for m in bundle.model_metrics], ["M1", "M2", "M3"])
        self.assertEqual(bundle.model_metrics[0].n_clusters, 15)

        # R2 deve crescer progressivamente de M1 -> M2 -> M3
        r2_m1, r2_m2, r2_m3 = (m.r2 for m in bundle.model_metrics)
        self.assertGreater(r2_m2, r2_m1)
        self.assertGreater(r2_m3, r2_m2)

        # Demonstração do OVB: em M3 (com EF), o coeficiente de gênero fica mais próximo do verdadeiro (-0.12)
        coefs = bundle.coefficients_table
        fem_m2 = float(coefs[(coefs["model_id"] == "M2") & (coefs["term"] == "d_feminino")]["coef"].iloc[0])
        fem_m3 = float(coefs[(coefs["model_id"] == "M3") & (coefs["term"] == "d_feminino")]["coef"].iloc[0])
        self.assertLess(abs(fem_m3 - (-0.12)), abs(fem_m2 - (-0.12)))

        # Valida renderização de CSV, Markdown e Forest Plot PDF
        with tempfile.TemporaryDirectory() as tmp_dir:
            view = EconometricsView(
                outputs_dir=Path(tmp_dir),
                econometrics_config=EconometricsConfig(),
            )
            outputs = view.render_all(bundle)

            self.assertTrue(outputs.results_csv_path.exists())
            self.assertTrue(outputs.comparison_md_path.exists())
            self.assertIsNotNone(outputs.comparison_tex_path)
            self.assertIsNotNone(outputs.comparison_pdf_path)
            self.assertTrue(outputs.comparison_tex_path.exists())
            self.assertTrue(outputs.comparison_pdf_path.exists())
            self.assertTrue(outputs.forest_plot_pdf_path.exists())
            self.assertTrue(outputs.comparison_pdf_path.read_bytes().startswith(b"%PDF-"))
            self.assertTrue(outputs.forest_plot_pdf_path.read_bytes().startswith(b"%PDF-"))

            tex_text = outputs.comparison_tex_path.read_text(encoding="utf-8")
            self.assertIn(r"\begin{table}", tex_text)
            self.assertIn(r"\toprule", tex_text)
            self.assertIn(r"\bottomrule", tex_text)

            md_text = outputs.comparison_md_path.read_text(encoding="utf-8")
            self.assertIn("M1: Mincer Básico", md_text)
            self.assertIn("M3: + Efeitos Fixos", md_text)

            exported_csv = pd.read_csv(outputs.results_csv_path)
            self.assertIn("pct_effect", exported_csv.columns)
            self.assertIn("ci_low", exported_csv.columns)


if __name__ == "__main__":
    unittest.main()
