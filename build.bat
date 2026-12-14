@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist build mkdir build
clang++ -std=c++20 -O3 -Icpp cpp/main.cpp -o build/opt_bench.exe
if errorlevel 1 exit /b 1
clang++ -std=c++20 -O3 -Icpp cpp/test_geometry.cpp -o build/test_geometry.exe
if errorlevel 1 exit /b 1
echo Build succeeded: build\opt_bench.exe and build\test_geometry.exe
