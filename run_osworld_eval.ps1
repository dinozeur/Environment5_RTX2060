# PowerShell Script to Run OSWorld Evaluation with Agent S
# This script starts the necessary servers and runs the evaluation

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " OSWorld Evaluation with Agent S" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Configuration
$GroundingModel = "Qwen/Qwen2-VL-2B-Instruct"
$MainModel = "qwen2.5-coder:3b"
$GroundingPort = 8080
$OllamaPort = 11434

# Set HF_HOME to project directory
$env:HF_HOME = Join-Path $PSScriptRoot "hf_cache"
Write-Host "HF Cache: $env:HF_HOME" -ForegroundColor Yellow

# Add VMware to PATH
$vmwarePath = "E:\VMware Workstation Pro"
if (Test-Path $vmwarePath) {
    $env:PATH = "$vmwarePath;$env:PATH"
    Write-Host "VMware Path: $vmwarePath" -ForegroundColor Yellow
}

# Check if virtual environment is activated
if (-not $env:VIRTUAL_ENV) {
    Write-Host "Activating virtual environment..." -ForegroundColor Yellow
    $venvPath = Join-Path $PSScriptRoot "venv\Scripts\Activate.ps1"
    if (Test-Path $venvPath) {
        & $venvPath
    } else {
        Write-Host "Error: Virtual environment not found at $venvPath" -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "[Step 1/4] Checking Grounding Server..." -ForegroundColor Green

# Check if grounding server is already running
$groundingRunning = $false
try {
    $response = Invoke-WebRequest -Uri "http://localhost:$GroundingPort/health" -TimeoutSec 2 -ErrorAction SilentlyContinue
    if ($response.StatusCode -eq 200) {
        $groundingRunning = $true
        Write-Host "✅ Grounding server already running" -ForegroundColor Green
    }
} catch {
    Write-Host "Grounding server not running, will start it..." -ForegroundColor Yellow
}

# Start grounding server if not running
if (-not $groundingRunning) {
    Write-Host "Starting Grounding Server ($GroundingModel)..." -ForegroundColor Yellow
    Write-Host "(A new PowerShell window will open - please keep it open)" -ForegroundColor Cyan
    
    # Start grounding server in a new visible window
    Start-Process powershell -ArgumentList "-NoExit", "-Command", @"
cd '$PSScriptRoot'
.\venv\Scripts\Activate.ps1
`$env:HF_HOME='$PSScriptRoot\hf_cache'
Write-Host 'Starting Grounding Server...' -ForegroundColor Green
python serve_grounding.py --port $GroundingPort
"@
    
    Write-Host "Waiting for Grounding Server to start (this may take 1-2 minutes)..." -ForegroundColor Yellow
    $maxWait = 120
    $waited = 0
    $ready = $false
    
    while ($waited -lt $maxWait) {
        Start-Sleep -Seconds 5
        $waited += 5
        try {
            $response = Invoke-WebRequest -Uri "http://localhost:$GroundingPort/health" -TimeoutSec 3 -ErrorAction Stop
            if ($response.StatusCode -eq 200) {
                Write-Host "✅ Grounding Server is ready!" -ForegroundColor Green
                $ready = $true
                break
            }
        } catch {
            Write-Host "  Still waiting... ($waited seconds)" -ForegroundColor Gray
        }
    }
    
    if (-not $ready) {
        Write-Host "❌ Grounding server failed to start in time" -ForegroundColor Red
        Write-Host "Please check the Grounding Server window for errors" -ForegroundColor Yellow
        exit 1
    }
}

Write-Host ""
Write-Host "[Step 2/4] Checking Ollama..." -ForegroundColor Green

# Check if Ollama is running
$ollamaRunning = $false
try {
    $response = Invoke-WebRequest -Uri "http://localhost:$OllamaPort/api/tags" -TimeoutSec 5 -ErrorAction Stop
    if ($response.StatusCode -eq 200) {
        $ollamaRunning = $true
        Write-Host "✅ Ollama is running" -ForegroundColor Green
    }
} catch {
    Write-Host "⚠️  Ollama is not running. Please start Ollama first." -ForegroundColor Red
    Write-Host "Run: ollama serve" -ForegroundColor Yellow
    Write-Host "Error details: $_" -ForegroundColor Gray
    exit 1
}

# Check if model is available
Write-Host "Checking if model '$MainModel' is available..." -ForegroundColor Yellow
try {
    $models = Invoke-RestMethod -Uri "http://localhost:$OllamaPort/api/tags"
    $modelExists = $models.models | Where-Object { $_.name -eq $MainModel }
    
    if ($modelExists) {
        Write-Host "✅ Model '$MainModel' is available" -ForegroundColor Green
    } else {
        Write-Host "⚠️  Model '$MainModel' not found. Pulling..." -ForegroundColor Yellow
        & ollama pull $MainModel
        Write-Host "✅ Model pulled successfully" -ForegroundColor Green
    }
} catch {
    Write-Host "⚠️  Could not verify model availability" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[Step 3/5] Checking Virtual Machine Setup..." -ForegroundColor Green

# Check VM directory
$vmDataDir = Join-Path $PSScriptRoot "vmware_vm_data"
$zipFile = Join-Path $vmDataDir "Ubuntu-x86.zip"
$vm0Dir = Join-Path $vmDataDir "Ubuntu0"
$vmxFile = Join-Path $vm0Dir "Ubuntu0.vmx"

# Create vmware_vm_data directory if it doesn't exist
if (-not (Test-Path $vmDataDir)) {
    Write-Host "Creating VM data directory..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $vmDataDir -Force | Out-Null
}

# Check if VM is already extracted and configured
if (Test-Path $vmxFile) {
    Write-Host "[OK] Virtual Machine is ready at: $vm0Dir" -ForegroundColor Green
} else {
    Write-Host "Virtual Machine not found. Checking for zip file..." -ForegroundColor Yellow
    
    # Check if zip file exists
    if (Test-Path $zipFile) {
        Write-Host "[OK] Found VM archive: Ubuntu-x86.zip" -ForegroundColor Green
        Write-Host "Extracting VM files (this may take 2-3 minutes)..." -ForegroundColor Yellow
        
        # Extract to temporary location first
        $tempExtractDir = Join-Path $vmDataDir "temp_extract"
        if (Test-Path $tempExtractDir) {
            Remove-Item $tempExtractDir -Recurse -Force
        }
        
        try {
            Expand-Archive -Path $zipFile -DestinationPath $tempExtractDir -Force
            Write-Host "[OK] Extraction complete" -ForegroundColor Green
            
            # Find the extracted VM directory (could be at root or in a subfolder)
            $extractedFiles = Get-ChildItem -Path $tempExtractDir -Recurse -Filter "Ubuntu.vmx"
            if ($extractedFiles.Count -eq 0) {
                throw "Ubuntu.vmx not found in extracted files"
            }
            
            $sourceVmDir = $extractedFiles[0].Directory.FullName
            Write-Host "VM files found at: $sourceVmDir" -ForegroundColor Gray
            
            # Create Ubuntu0 directory
            if (Test-Path $vm0Dir) {
                Remove-Item $vm0Dir -Recurse -Force
            }
            New-Item -ItemType Directory -Path $vm0Dir -Force | Out-Null
            
            # Move all VM files to Ubuntu0
            Write-Host "Organizing VM files..." -ForegroundColor Yellow
            Get-ChildItem -Path $sourceVmDir -File | Copy-Item -Destination $vm0Dir -Force
            
            # Rename files from Ubuntu.* to Ubuntu0.*
            Get-ChildItem -Path $vm0Dir -Filter "Ubuntu.*" | ForEach-Object {
                $newName = $_.Name -replace "^Ubuntu\.", "Ubuntu0."
                Rename-Item -Path $_.FullName -NewName $newName -Force
            }
            
            # Clean up temp directory
            Remove-Item $tempExtractDir -Recurse -Force
            
            Write-Host "[OK] Virtual Machine configured successfully" -ForegroundColor Green
            Write-Host "     Location: $vm0Dir" -ForegroundColor Gray
        } catch {
            Write-Host "[ERROR] Failed to extract/configure VM: $_" -ForegroundColor Red
            Write-Host "Please manually extract Ubuntu-x86.zip to vmware_vm_data/Ubuntu0/" -ForegroundColor Yellow
            exit 1
        }
    } else {
        Write-Host "[INFO] VM archive not found. OSWorld will download it automatically." -ForegroundColor Yellow
        Write-Host "       (This is a ~11GB download and may take time)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "[Step 4/5] Configuration" -ForegroundColor Green
Write-Host "  - Grounding Model: $GroundingModel" -ForegroundColor Cyan
Write-Host "  - Main Model: $MainModel" -ForegroundColor Cyan
Write-Host "  - Grounding URL: http://localhost:$GroundingPort/generate" -ForegroundColor Cyan
Write-Host "  - Ollama URL: http://localhost:$OllamaPort/v1" -ForegroundColor Cyan

Write-Host ""
Write-Host "[Step 5/5] Running OSWorld Evaluation..." -ForegroundColor Green
Write-Host ""

# Parse command line arguments or use defaults
$evalArgs = @(
    "--grounding_url", "http://localhost:$GroundingPort/generate",
    "--main_model_url", "http://localhost:$OllamaPort/v1",
    "--main_model_name", $MainModel,
    "--provider_name", "vmware",  # Change to your provider
    "--os_type", "Ubuntu",
    "--test_set", "test_small.json",  # Start with small test set
    "--max_steps", "15",
    "--sleep_after_execution", "3.0"
)

# Add any additional arguments passed to this script
$evalArgs += $args

Write-Host "Running: python run_osworld_eval.py $evalArgs" -ForegroundColor Yellow
Write-Host ""

# Run evaluation
try {
    & python run_osworld_eval.py @evalArgs
    $exitCode = $LASTEXITCODE
    
    Write-Host ""
    if ($exitCode -eq 0) {
        Write-Host "========================================" -ForegroundColor Green
        Write-Host " ✅ Evaluation Completed Successfully!" -ForegroundColor Green
        Write-Host "========================================" -ForegroundColor Green
    } else {
        Write-Host "========================================" -ForegroundColor Red
        Write-Host " ❌ Evaluation Failed" -ForegroundColor Red
        Write-Host "========================================" -ForegroundColor Red
    }
} catch {
    Write-Host "Error running evaluation: $_" -ForegroundColor Red
    $exitCode = 1
}

# Cleanup
Write-Host ""
Write-Host "Press any key to exit (servers will keep running)..." -ForegroundColor Yellow
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")

exit $exitCode

