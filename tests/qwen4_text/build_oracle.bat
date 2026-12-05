@echo off
rem Test-only: compiles tests\template_oracle\oracle.cpp against an EXTERNAL llama.cpp tree's Jinja engine (MIT) into OUTDIR,
rem without touching the WHIRL build (same sources as tests\template_oracle\CMakeLists.txt). Never shipped.
rem   build_oracle.bat LLAMACPP_SRC OUTDIR
rem SPDX-License-Identifier: Apache-2.0
setlocal
set "LL=%~1"
set "OUT=%~2"
if "%OUT%"=="" (
  echo usage: build_oracle.bat LLAMACPP_SRC OUTDIR
  exit /b 2
)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || exit /b 1
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /std:c++17 /EHsc /O2 /W0 /bigobj /utf-8 /I"%LL%\common" /I"%LL%\vendor" /I"%LL%\ggml\include" ^
  "%~dp0..\template_oracle\oracle.cpp" "%LL%\common\jinja\caps.cpp" "%LL%\common\jinja\lexer.cpp" ^
  "%LL%\common\jinja\parser.cpp" "%LL%\common\jinja\runtime.cpp" "%LL%\common\jinja\string.cpp" ^
  "%LL%\common\jinja\value.cpp" "%LL%\common\json.cpp" "%LL%\common\unicode.cpp" ^
  /Fo"%OUT%\\" /Fe"%OUT%\whirl-template-oracle.exe"
exit /b %ERRORLEVEL%
