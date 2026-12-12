@echo off
rem Experiment 09 full run (about 40 minutes). Run it on a quiet machine on AC power:
rem close PyCharm, browsers, Slack and other projects first, then from Windows Terminal:
rem
rem     cd C:\Users\Lenovo\PycharmProjects\Convex-Optimization-Mid-Project-
rem     experiments\starts\09-best-of-starts\run_all.cmd
rem
rem It runs both parts from scratch and logs to %TEMP%\exp09-best-of-starts.log.

cd /d "%~dp0\..\.."
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set LOG=%TEMP%\exp09-best-of-starts.log

echo started %date% %time% > "%LOG%"
echo == choice: the arm once per instance at 5 s and 20 s >> "%LOG%"
.venv\Scripts\python.exe -B experiments\starts\09-best-of-starts\run.py --only choice >> "%LOG%" 2>&1
echo == course: reviewed against best-of-two, 20 s, 5 passes >> "%LOG%"
.venv\Scripts\python.exe -B experiments\starts\09-best-of-starts\run.py --only course >> "%LOG%" 2>&1
echo finished %date% %time% >> "%LOG%"
echo Done. Log: %LOG%
