@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "python\python.exe" goto missing
if not exist "portable_studio.py" goto missing
if not exist "Models\hyperswap_1a_256.onnx" goto missing
if not exist "video-engine\ffmpeg.exe" goto missing

echo Starting FaceFusion Studio...
if /I "%~1"=="--self-test" goto selftest
python\python.exe -u -B -X faulthandler portable_studio.py
goto done

:selftest
python\python.exe -u -B -X faulthandler portable_studio.py --self-test

:done
set "RC=%ERRORLEVEL%"
popd
if "%RC%"=="0" exit /b 0
echo Launch failed with code %RC%. Please share the error above.
if /I not "%~1"=="--self-test" pause
exit /b %RC%

:missing
echo Files are missing. Extract the entire ZIP before running this BAT.
if /I not "%~1"=="--self-test" pause
popd
exit /b 1
