@echo off
setlocal enabledelayedexpansion

:: ==========================================
:: 1. Set your Ngrok URL here
:: ==========================================
set API_URL=https://bernice-reobtainable-unimpeachably.ngrok-free.dev/predict

echo [INFO] Extracting last 64 days from validate_dataset.csv...

:: ==========================================
:: 2. Use PowerShell for Data Processing
:: ==========================================
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$csv = Import-Csv 'validate_dataset.csv' | Select-Object -Last 64;" ^
    "$features = @(foreach ($row in $csv) {" ^
    "    ,@([double]$row.Weekday, [double]$row.Is_Holiday, [double]$row.Temperature, [double]$row.Rainfall, [double]$row.Is_Promotion, [double]$row.Station_Flow, [double]$row.Footfall)" ^
    "});" ^
    "$jsonBody = @{ features = $features } | ConvertTo-Json -Depth 10 -Compress;" ^
    "Write-Host '[INFO] Sending request to Kaggle Server...';" ^
    "try {" ^
    "    $resp = Invoke-RestMethod -Method Post -Uri '%API_URL%' -Body $jsonBody -ContentType 'application/json' -ErrorAction Stop;" ^
    "    Write-Host '==========================================' -ForegroundColor Green;" ^
    "    Write-Host '   Remote Prediction (Next 7 Days)       ' -ForegroundColor Green;" ^
    "    Write-Host '==========================================' -ForegroundColor Green;" ^
    "    $i = 1;" ^
    "    foreach ($v in $resp.forecast) {" ^
    "        Write-Host ('Day {0}: {1} people' -f $i, $v) -ForegroundColor Cyan;" ^
    "        $i++;" ^
    "    }" ^
    "    Write-Host '==========================================' -ForegroundColor Green;" ^
    "} catch {" ^
    "    Write-Host 'Error calling API: ' $_.Exception.Message -ForegroundColor Red;" ^
    "    if ($_.ErrorDetails) { Write-Host 'Server Details: ' $_.ErrorDetails.Message -ForegroundColor Red }" ^
    "}"

echo.
echo [INFO] Process finished.
pause