## Prerequisites
1. **VMware Workstation Pro** (v17+) installed.
2. **Ollama** installed and running.
   - Pull worker model: `ollama pull qwen2.5-coder:3b`
3. **Python 3.10+**.
4. **Install Dependencies**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. **VMware Path**: 
edit `run_osworld_eval.ps1` line 19:
```powershell
$vmwarePath = "E:\VMware Workstation Pro"  # Change this to your path
```

## How to Run

We provide easy-to-use scripts for both interactive use and benchmark evaluation.

### 1. Interactive Chat Mode (Recommended)
Talk to the agent directly and ask it to perform tasks on your computer.

```powershell
# Double-click 'run_local.bat' or run:
.\run_local.bat
```
*Note: This will start the Grounding Server automatically.*

### 2. Benchmark Evaluation
Run the full OSWorld evaluation suite (or resume from where you left off):

```powershell
.\run_osworld_eval.ps1
```
