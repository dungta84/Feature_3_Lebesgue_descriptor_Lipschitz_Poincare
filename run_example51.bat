@echo off
REM Example 5.1 of the Feature 3 manuscript
cd /d "%~dp0"
chcp 65001 > nul
set PYTHONUTF8=1
if not exist results_example51 mkdir results_example51
python run_example51.py > results_example51\run_log.txt 2>&1
python plot_example51_setup.py >> results_example51\run_log.txt 2>&1
python analyse_example51_B.py >> results_example51\run_log.txt 2>&1
python analyse_example51_poincare.py >> results_example51\run_log.txt 2>&1
echo Exit code %errorlevel% >> results_example51\run_log.txt
type results_example51\run_log.txt
pause
