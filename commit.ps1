# Script para adicionar, commitar e (opcional) enviar ao GitHub
# Execute no PowerShell: .\commit.ps1

Set-Location $PSScriptRoot

git add .gitignore configs/ requirements.txt scripts/ src/
git status
git commit -m "Add fairness-aware aerial detection: configs, scripts and src"
Write-Host "`nPara enviar ao GitHub, execute: git push -u origin main"
git push -u origin main
