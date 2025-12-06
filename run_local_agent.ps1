# run_local_agent.ps1

# Check if running in venv
if (-not (Test-Path "env:VIRTUAL_ENV")) {
    Write-Host "Activating virtual environment..."
    .\venv\Scripts\Activate.ps1
}

# Set Hugging Face cache to local directory to save C: drive space
$env:HF_HOME = Join-Path $PSScriptRoot "hf_cache"
if (-not (Test-Path $env:HF_HOME)) {
    New-Item -ItemType Directory -Path $env:HF_HOME | Out-Null
    Write-Host "Created local cache directory at $env:HF_HOME"
}
Write-Host "Using cache directory: $env:HF_HOME"

# Configuration
# Switch to Qwen2-VL-2B-Instruct which is much lighter (2B parameters) and fits easily in 6GB VRAM
$GroundingModel = "Qwen/Qwen2-VL-2B-Instruct" 
# Use qwen2.5-coder:3b for better code generation (smaller, more efficient for RTX 2060)
$MainModel = "qwen2.5-coder:3b"
$MainModelUrl = "http://localhost:11434/v1"
$GroundingPort = 8080
$GroundingUrl = "http://localhost:$GroundingPort/v1"

Write-Host "=========================================="
Write-Host "      Agent S - Local Deployment          "
Write-Host "      (Optimized for RTX 2060)            "
Write-Host "=========================================="
Write-Host ""
Write-Host "This script will help you run Agent S locally."
Write-Host "Prerequisites:"
Write-Host "1. Ollama running with 'qwen2.5-coder:3b' model"
Write-Host "   Run: ollama pull qwen2.5-coder:3b"
Write-Host "2. Python dependencies installed (including bitsandbytes)."
Write-Host ""

# Step 1: Grounding Server
$startGrounding = Read-Host "Do you want to start the Local Grounding Server (UI-TARS)? (y/n) [y]"
if ($startGrounding -eq "" -or $startGrounding -eq "y") {
    Write-Host "Starting Grounding Server in a new window..."
    # Explicitly use the full path to the activate script
    $ActivateScript = Join-Path $PSScriptRoot "venv\Scripts\Activate.ps1"
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "& { . '$ActivateScript'; python serve_grounding.py --model $GroundingModel --port $GroundingPort }"
    
    Write-Host "Waiting for you to confirm Grounding Server is ready..."
    Pause
}

# Step 2: Main Agent
Write-Host "Starting Agent S..."
Write-Host "Connecting to Main Model at: $MainModelUrl (Model: $MainModel)"
Write-Host "Connecting to Grounding Model at: $GroundingUrl"

python -m gui_agents.s3.cli_app `
    --provider openai `
    --model $MainModel `
    --model_url $MainModelUrl `
    --model_api_key "ollama" `
    --ground_provider huggingface `
    --ground_url $GroundingUrl `
    --ground_api_key "local" `
    --ground_model "ui-tars" `
    --grounding_width 1920 `
    --grounding_height 1080

