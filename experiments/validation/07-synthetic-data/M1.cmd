@echo off
rem Experiment 07, milestone M1: runtime and scaling (about 55 minutes).
rem The runs depend on wall-clock deadlines, so run on a quiet machine on AC power: close PyCharm,
rem browsers, Slack and other projects first, then from Windows Terminal:
rem
rem     cd C:\Users\Lenovo\PycharmProjects\Convex-Optimization-Mid-Project-
rem     experiments\validation\07-synthetic-data\M1.cmd
rem
rem It regenerates the suite (same content hashes), then reruns every M1 part from scratch.
rem Log: %TEMP%\exp07-m1.log. Outputs: results\validation\07-synthetic-data\tables and figures.

cd /d "%~dp0\..\.."
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set LOG=%TEMP%\exp07-m1.log

echo started %date% %time% > "%LOG%"
echo == generate the suite >> "%LOG%"
.venv\Scripts\python.exe -B experiments\validation\07-synthetic-data\run.py --only generate >> "%LOG%" 2>&1
echo == scaling: course runner, 57 instances at 5 s and 20 s (about 30 minutes) >> "%LOG%"
.venv\Scripts\python.exe -B experiments\validation\07-synthetic-data\run.py --only scaling --fresh >> "%LOG%" 2>&1
echo == stages: seed 0 of every configuration at 5 s and 20 s (about 9 minutes) >> "%LOG%"
.venv\Scripts\python.exe -B experiments\validation\07-synthetic-data\run.py --only stages >> "%LOG%" 2>&1
echo == slow machine: 5 s solver at x0.5, x1, x2 (about 12 minutes) >> "%LOG%"
.venv\Scripts\python.exe -B experiments\validation\07-synthetic-data\run.py --only slow_machine >> "%LOG%" 2>&1
echo finished %date% %time% >> "%LOG%"
echo Done. Log: %LOG%
