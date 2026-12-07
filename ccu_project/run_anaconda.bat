@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\Anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "C:\ProgramData\miniconda3" "C:\anaconda3" "%LOCALAPPDATA%\anaconda3") do (
  if exist "%%~P\Scripts\activate.bat" if not defined ACT set "ACT=%%~P\Scripts\activate.bat"
)
if not defined ACT (
  echo conda not found > run_log_anaconda.txt
  exit /b 1
)
call "%ACT%" YEONJIN
echo === env === > run_log_anaconda.txt
echo activate: %ACT% >> run_log_anaconda.txt
python -c "import sys; print(sys.executable, sys.version)" >> run_log_anaconda.txt 2>&1
python -c "import sklearn, pandas, numpy; print('sklearn', sklearn.__version__, 'pandas', pandas.__version__, 'numpy', numpy.__version__)" >> run_log_anaconda.txt 2>&1
python -c "import lightgbm; print('lightgbm', lightgbm.__version__)" >> run_log_anaconda.txt 2>&1
python -c "import torch; print('torch', torch.__version__)" >> run_log_anaconda.txt 2>&1
for %%S in (step1_ccu step2_forecast step3_prep_race step3b_fix_rounds step3_update_eval step3c_race_effects step4_report) do (
  echo === %%S === >> run_log_anaconda.txt
  python %%S.py >> run_log_anaconda.txt 2>&1
)
echo === done === >> run_log_anaconda.txt
