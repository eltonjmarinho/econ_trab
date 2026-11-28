# Análise Econômica dos Microdados da RAIS (Paraíba 2017) — Arquitetura MVC

Pipeline modular em **Python** estruturado sob o padrão **MVC (Model-View-Controller)** para ingestão oficial via FTP da RAIS, tratamento econômico de microdados, análise exploratória (EDA) e estimação econométrica progressiva (equações de salário de Mincer com controles demográficos/firma e efeitos fixos de ocupação e setor, com erros-padrão clusterizados por município).

---

## Arquitetura e Estrutura do Projeto

```text
econ_trab/
├── config/
│   └── settings.json                     # Parâmetros configuráveis (FTP, layout, filtros, EDA, econometria)
├── data/
│   ├── raw/
│   │   ├── PB2017.7z                     # Microdados brutos da RAIS PB 2017 (baixados via FTP)
│   │   └── layouts/
│   │       └── RAIS_vinculos_layout2017.xls
│   └── processed/
│       └── rais_pb_2017_processed.csv    # Base tratada com colunas essenciais e variáveis Mincerianas
├── outputs/
│   ├── resumo_estatistico_sexo_escolaridade.csv
│   ├── resumo_estatistico_sexo_escolaridade.tex
│   ├── resumo_estatistico_sexo_escolaridade.pdf
│   ├── distribuicao_ln_salario_porte_empresa.pdf
│   ├── perfil_idade_rendimento_escolaridade.pdf
│   ├── resultados_regressoes_progressivas.csv
│   ├── tabela_comparativa_modelos.md
│   ├── tabela_comparativa_modelos.tex
│   ├── tabela_comparativa_modelos.pdf
│   └── forest_plot_genero_raca_efeitos_fixos.pdf
├── src/
│   ├── models/
│   │   ├── rais_downloader_model.py      # Download FTP com retries, backoff e escrita atômica
│   │   ├── data_model.py                 # Leitura em chunks, limpeza econômica e engenharia de variáveis
│   │   ├── eda_model.py                  # Agregações estatísticas (sem plotagem)
│   │   └── econometrics_model.py         # Estimação M1, M2 e M3 (pyfixest + cluster por município)
│   ├── views/
│   │   ├── report_view.py                # Menu interativo, avisos e resumos no terminal
│   │   ├── eda_view.py                   # Exportação CSV/TEX/PDF e gráficos vetoriais de EDA
│   │   └── econometrics_view.py          # Tabelas CSV/MD/TEX/PDF e Forest Plot vetorial (.pdf)
│   ├── controllers/
│   │   └── analysis_controller.py        # Orquestração completa do fluxo MVC e menu interativo
│   └── utils/
│       ├── config.py                     # Carregamento e validação tipada de config/settings.json
│       └── logger.py                     # Configuração padronizada de logging
├── tests/                                # Suíte de testes unitários (unittest / pytest)
├── main.py                               # Ponto de entrada (menu interativo e CLI --stage)
├── requirements.txt                      # Versões exatas dos pacotes utilizados
└── README.md
```

---

## Pré-requisitos e Instalação

1. **Python 3.10+** instalado.
2. **Crie e ative o ambiente virtual:**
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Instale as dependências com versões exatas:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Como Executar

### 1. Menu Numérico Interativo (Padrão)

Execute o orquestrador sem argumentos para abrir o menu no terminal:

```bash
python main.py
```

Opções disponíveis no menu:
- **`[1]` Download da base de dados (`PB2017.7z`)** — baixa do FTP oficial `ftp.mtps.gov.br` para `data/raw/`. Caso o arquivo já exista, exibe um `[WARNING]` pedindo para escolher outra opção.
- **`[2]` Download do layout oficial da RAIS 2017** — identifica e baixa o layout de vínculos compatível com 2017 para `data/raw/layouts/`. Caso já exista, exibe um `[WARNING]` pedindo para escolher outra opção.
- **`[3]` Exploração e tratamento dos dados** — limpa nulos/ignorados, aplica filtros econômicos (vínculo ativo, idade 18–65 anos, remuneração ≥ R$ 937,00), cria `ln_salario`, `experiencia` e `experiencia_quad`, salva em `data/processed/` e gera os outputs de EDA.
- **`[4]` Estimação econométrica progressiva (M1, M2, M3)** — roda Mincer Básico, + Controles Demográficos/Firma e + Efeitos Fixos de CBO (1º dígito) e CNAE (Divisão), com erros-padrão clusterizados por município.
- **`[5]` Geração de gráficos vetoriais (`.pdf`) e tabelas (`.tex` / `.pdf`)** — gera todos os gráficos vetoriais em `.pdf` e todas as tabelas acadêmicas em `.tex` (`booktabs`) e `.pdf` na pasta `outputs/`.
- **`[6]` Execução completa de todas as etapas em sequência** — executa o pipeline ponta a ponta (pulando downloads já presentes).
- **`[0]` Sair** — encerra o programa.

### 2. Execução Direta por Linha de Comando (Opcional)

Para automação ou execução não-interativa de uma etapa específica:

```bash
python main.py --stage all
python main.py --stage ingest
python main.py --stage process
python main.py --stage eda
python main.py --stage econometrics
python main.py --stage outputs
```

---

## Executando os Testes

```bash
python -m unittest discover -s tests -v
```
