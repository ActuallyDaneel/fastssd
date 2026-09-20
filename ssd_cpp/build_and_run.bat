@echo off
if not exist bin mkdir bin

set "CXX=g++"
set "MSYS_PATH="

REM Check if g++ is in PATH
where g++ >nul 2>nul
if %errorlevel% equ 0 goto :found

REM Check common MSYS2 paths
if exist "C:\msys64\mingw64\bin\g++.exe" (
    set "CXX=C:\msys64\mingw64\bin\g++.exe"
    set "MSYS_PATH=C:\msys64\mingw64\bin"
    goto :found
)
if exist "C:\msys64\ucrt64\bin\g++.exe" (
    set "CXX=C:\msys64\ucrt64\bin\g++.exe"
    set "MSYS_PATH=C:\msys64\ucrt64\bin"
    goto :found
)
if exist "C:\msys64\usr\bin\g++.exe" (
    set "CXX=C:\msys64\usr\bin\g++.exe"
    set "MSYS_PATH=C:\msys64\usr\bin"
    goto :found
)

echo g++ not found in PATH or common MSYS2 locations.
echo Please ensure g++ is in your PATH or edit this script to point to it.
exit /b 1

:found
echo Using compiler: %CXX%
if defined MSYS_PATH set "PATH=%MSYS_PATH%;%PATH%"

"%CXX%" -O3 -march=native -std=c++17 -I"..\fftw-3.3.5-dll64" -L"..\fftw-3.3.5-dll64" -o bin/benchmark_ssd.exe main.cpp ssd.cpp -lfftw3-3
if %errorlevel% neq 0 (
    echo Compilation failed!
    exit /b 1
)

echo Copying FFTW DLL...
copy /Y "..\fftw-3.3.5-dll64\libfftw3-3.dll" "bin\libfftw3-3.dll" >nul
if %errorlevel% neq 0 (
    echo Failed to copy FFTW DLL!
    exit /b %errorlevel%
)

echo Compilation successful.
bin\benchmark_ssd.exe
