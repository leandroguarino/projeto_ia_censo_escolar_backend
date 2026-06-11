# School Classification API

API FastAPI para classificação de escolas usando um modelo de Decision Tree Classifier treinado com dados do Censo Escolar.

## Tecnologias

- FastAPI 0.115.0
- Uvicorn 0.32.0
- scikit-learn 1.5.2
- joblib 1.4.2
- numpy 1.26.4

## Pré-requisitos

- Python 3.12+
- pip

## Instalação

1. Clone o repositório e navegue até a pasta backend:
```bash
cd backend
```

2. Crie um ambiente virtual:
```bash
python3 -m venv venv
```

3. Ative o ambiente virtual:
```bash
# Linux/Mac
source venv/bin/activate

# Windows
venv\Scripts\activate
```

4. Instale as dependências:
```bash
pip install -r requirements.txt
```

## Execução

Execute a API com o seguinte comando:

```bash
python main.py
```

Ou usando uvicorn diretamente:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

A API estará disponível em `http://localhost:8000`

## Endpoints

### GET /
Retorna informações sobre a API.

**Response:**
```json
{
  "message": "School Classification API",
  "model": "Decision Tree Classifier",
  "endpoint": "/predict",
  "method": "POST"
}
```

### POST /predict
Classifica uma escola com base nos dados fornecidos.

**Request Body:**
```json
{
  "QT_MAT_BAS": 500.0,
  "QT_MAT_INF": 10.0,
  "QT_MAT_INF_CRE": 5.0,
  "QT_MAT_INF_PRE": 5.0,
  "QT_MAT_FUND": 300.0,
  "QT_MAT_FUND_AI": 150.0,
  "QT_MAT_FUND_AF": 150.0,
  "QT_MAT_MED": 50.0,
  "QT_MAT_PROF": 10.0,
  "QT_MAT_PROF_TEC": 5.0,
  "QT_MAT_EJA": 100.0,
  "QT_DOC_INF": 5.0,
  "QT_DOC_INF_CRE": 2.0,
  "QT_DOC_INF_PRE": 3.0,
  "QT_DOC_FUND": 20.0,
  "QT_DOC_FUND_AI": 10.0,
  "QT_DOC_FUND_AF": 10.0,
  "QT_DOC_MED": 5.0,
  "QT_DOC_PROF": 2.0,
  "QT_DOC_PROF_TEC": 1.0,
  "QT_DOC_EJA": 10.0
}
```

**Response:**
```json
{
  "prediction": "ESCOLA_PEQUENA",
  "status": "success"
}
```

## Classes de Classificação

O modelo pode classificar as escolas em 4 categorias:
- `ESCOLA_FUND` - Escolas com foco no ensino fundamental
- `ESCOLA_MED` - Escolas com foco no ensino médio
- `ESCOLA_PEQUENA` - Escolas de pequeno porte
- `ESCOLA_TAMANHO_MEDIO` - Escolas de porte médio

## Documentação da API

Após iniciar a API, acesse:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Gerar Dados de Exemplo

Para gerar um CSV com dados de exemplo para testes:

```bash
python generate_sample_data.py
```

Isso criará o arquivo `sample_schools.csv` com 30 escolas com dados aleatórios.

## CORS

A API está configurada para aceitar requisições de:
- `http://localhost:5173` (Vite dev server)
- `http://localhost:3000` (React dev server)

## Estrutura do Projeto

```
backend/
├── main.py                    # Aplicação FastAPI
├── dt_classifier.joblib       # Modelo treinado
├── requirements.txt           # Dependências Python
├── generate_sample_data.py   # Script para gerar dados de exemplo
├── sample_schools.csv        # Dados de exemplo
├── .gitignore
└── README.md
```
