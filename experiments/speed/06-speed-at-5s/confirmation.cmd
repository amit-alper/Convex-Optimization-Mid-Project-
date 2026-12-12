@echo off
rem Experiment 06 confirmation run (about 75 minutes). Run it on a quiet machine on AC power:
rem close PyCharm, browsers, Slack and other projects first, then from Windows Terminal:
rem
rem     cd C:\Users\Lenovo\PycharmProjects\Convex-Optimization-Mid-Project-
rem     experiments\speed\06-speed-at-5s\confirmation.cmd
rem
rem It reruns every part from scratch under the same conditions and logs to %TEMP%\exp06-confirmation.log.

cd /d "%~dp0\..\.."
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set LOG=%TEMP%\exp06-confirmation.log

echo started %date% %time% > "%LOG%"
echo == 5 s: N = 0.5 to 4, 5 repeats >> "%LOG%"
.venv\Scripts\python.exe -B experiments\speed\06-speed-at-5s\run.py --only speedup --factors 0.5 0.75 1 1.25 1.5 2 4 --repeats 5 >> "%LOG%" 2>&1
echo == 20 s: N = 0.5 to 2, 3 repeats >> "%LOG%"
.venv\Scripts\python.exe -B experiments\speed\06-speed-at-5s\run.py --only speedup20 >> "%LOG%" 2>&1
echo == course runner at 5 s and 20 s, and the C_3 probe >> "%LOG%"
.venv\Scripts\python.exe -B experiments\speed\06-speed-at-5s\run.py --only course >> "%LOG%" 2>&1
echo finished %date% %time% >> "%LOG%"
echo Done. Log: %LOG%
