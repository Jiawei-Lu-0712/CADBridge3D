@echo off
setlocal

set "GT=%~dp0GeoTransformer"
if not exist "%GT%\setup.py" (
  echo Clone the official GeoTransformer repository into:
  echo   %GT%
  exit /b 1
)

pushd "%GT%"
python setup.py build_ext --inplace
set "RC=%ERRORLEVEL%"
popd

if not "%RC%"=="0" exit /b %RC%
echo GeoTransformer extension build completed.
endlocal
