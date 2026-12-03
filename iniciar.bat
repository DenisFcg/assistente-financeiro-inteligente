@echo off
rem Abre o Assistente Financeiro Inteligente no navegador.
rem Na primeira vez cria o ambiente virtual e instala as dependencias.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Criando o ambiente virtual e instalando as dependencias...
    python -m venv .venv || goto :erro
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :erro
)
".venv\Scripts\python.exe" -m streamlit run app.py --browser.gatherUsageStats false
goto :eof

:erro
echo.
echo Nao foi possivel preparar o ambiente. Confira se o Python 3.11 ou mais novo esta instalado.
pause
