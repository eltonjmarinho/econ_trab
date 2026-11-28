"""Ponto de entrada da aplicação MVC de análise de dados da RAIS."""

from __future__ import annotations

import argparse
import sys

from src.controllers.analysis_controller import AnalysisController
from src.utils.config import load_config
from src.utils.logger import setup_logging


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orquestrador MVC do pipeline de análise econômica da RAIS (PB 2017)."
    )
    parser.add_argument(
        "--stage",
        choices=("all", "ingest", "process", "eda", "econometrics", "outputs"),
        default=None,
        help=(
            "Executa diretamente uma etapa sem abrir o menu interativo: "
            "all, ingest, process, eda, econometrics ou outputs."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Carrega configurações, inicializa logging e abre o menu interativo (ou executa --stage)."""
    args = _parse_args(argv)
    config = load_config()
    setup_logging(config.logging.level)

    controller = AnalysisController(config=config)

    if args.stage is None:
        return controller.run_interactive_menu()
    if args.stage == "ingest":
        results = controller.run_full_ingestion()
        return 0 if all(item.success for item in results) else 1
    if args.stage == "process":
        controller.run_data_processing()
        return 0
    if args.stage == "eda":
        controller.run_eda()
        return 0
    if args.stage == "econometrics":
        controller.run_econometrics()
        return 0
    if args.stage == "outputs":
        controller.run_generate_plots_and_tables()
        return 0

    return 0 if controller.run_pipeline() else 1


if __name__ == "__main__":
    sys.exit(main())
