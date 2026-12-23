@echo off
setlocal enabledelayedexpansion
title ActiveCar Environment Setup Wizard

:MENU
cls
echo ===================================================================
echo             ActiveCar / AssettoCorsaGym Setup Wizard
echo ===================================================================
echo.
echo Current Directory: %~dp0
echo Target Environment: p309
echo.
echo Please select an option:
echo.
echo   [1] Full Setup (Find paths, configure PYTHONPATH, install deps, verify)
echo   [2] Auto-Locate AssettoCorsaEnv ^& Configure PYTHONPATH in Conda
echo   [3] Install/Upgrade Core Python Dependencies (mss, pygetwindow, etc.)
echo   [4] Register Jupyter Kernel (Python p309)
echo   [5] Run Environment ^& AssettoCorsaEnv Import Diagnostic Check
echo   [6] Exit
echo.
echo ===================================================================
set /p "CHOICE=Enter choice [1-6]: "

if "%CHOICE%"=="1" goto FULL_SETUP
if "%CHOICE%"=="2" goto SETUP_PATHS
if "%CHOICE%"=="3" goto INSTALL_DEPS
if "%CHOICE%"=="4" goto SETUP_KERNEL
if "%CHOICE%"=="5" goto RUN_TEST
if "%CHOICE%"=="6" goto EXIT_SCRIPT
goto MENU

:: =====================================================================
:: 1. FULL SETUP
:: =====================================================================
:FULL_SETUP
cls
echo -------------------------------------------------------------------
echo  [1] FULL SETUP CONFIRMATION
echo -------------------------------------------------------------------
echo This will:
echo   - Activate Conda environment 'p309'
echo   - Auto-detect where 'AssettoCorsaEnv' is located on your disk
echo   - Permanently register all required paths into Conda's PYTHONPATH
echo   - Install missing dependencies (mss, pygetwindow, etc.)
echo   - Register the p309 Jupyter kernel
echo   - Run the diagnostic import check
echo.
set /p "CONFIRM=Do you want to proceed? (Y/N): "
if /i not "%CONFIRM%"=="Y" goto MENU

call :ACTIVATE_CONDA
if %ERRORLEVEL% neq 0 goto PAUSE_MENU

call :DO_SETUP_PATHS
call :DO_INSTALL_DEPS
call :DO_SETUP_KERNEL
call :DO_RUN_TEST
goto PAUSE_MENU

:: =====================================================================
:: 2. REGISTER PATHS
:: =====================================================================
:SETUP_PATHS
cls
echo -------------------------------------------------------------------
echo  [2] CONFIGURE PYTHONPATH IN CONDA
echo -------------------------------------------------------------------
echo This will scan for 'AssettoCorsaEnv' and set PYTHONPATH permanently
echo in the 'p309' Conda environment.
echo.
set /p "CONFIRM=Proceed with path search and configuration? (Y/N): "
if /i not "%CONFIRM%"=="Y" goto MENU

call :ACTIVATE_CONDA
if %ERRORLEVEL% neq 0 goto PAUSE_MENU
call :DO_SETUP_PATHS
goto PAUSE_MENU

:: =====================================================================
:: 3. INSTALL DEPENDENCIES
:: =====================================================================
:INSTALL_DEPS
cls
echo -------------------------------------------------------------------
echo  [3] INSTALL CORE PYTHON DEPENDENCIES
echo -------------------------------------------------------------------
echo Packages to install / upgrade:
echo   - mss, pygetwindow (Desktop frame grabber)
echo   - matplotlib, ipykernel, ipympl, ipywidgets
echo   - typing-extensions (Upgrade to prevent IPython TypeVar conflict)
echo.
set /p "CONFIRM=Proceed with package installation? (Y/N): "
if /i not "%CONFIRM%"=="Y" goto MENU

call :ACTIVATE_CONDA
if %ERRORLEVEL% neq 0 goto PAUSE_MENU
call :DO_INSTALL_DEPS
goto PAUSE_MENU

:: =====================================================================
:: 4. REGISTER JUPYTER KERNEL
:: =====================================================================
:SETUP_KERNEL
cls
echo -------------------------------------------------------------------
echo  [4] REGISTER JUPYTER KERNEL
echo -------------------------------------------------------------------
echo Links the active 'p309' environment to Jupyter as 'Python (p309)'.
echo.
set /p "CONFIRM=Register Jupyter kernel? (Y/N): "
if /i not "%CONFIRM%"=="Y" goto MENU

call :ACTIVATE_CONDA
if %ERRORLEVEL% neq 0 goto PAUSE_MENU
call :DO_SETUP_KERNEL
goto PAUSE_MENU

:: =====================================================================
:: 5. DIAGNOSTIC IMPORT CHECK
:: =====================================================================
:RUN_TEST
cls
echo -------------------------------------------------------------------
echo  [5] RUN DIAGNOSTIC IMPORT CHECK
echo -------------------------------------------------------------------
echo Testing imports in p309: torch, gym, cv2, mss, pygetwindow, AssettoCorsaEnv
echo.
call :ACTIVATE_CONDA
if %ERRORLEVEL% neq 0 goto PAUSE_MENU
call :DO_RUN_TEST
goto PAUSE_MENU

:: =====================================================================
:: SUBROUTINES
:: =====================================================================

:ACTIVATE_CONDA
echo [STEP] Checking Conda activation...
where conda >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] 'conda' command not found. Run this from an Anaconda Prompt!
    exit /b 1
)

echo [STEP] Activating environment 'p309'...
call conda activate p309 >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [OK] 'p309' is active.
    exit /b 0
)

echo [WARNING] Conda environment 'p309' was not found.
set /p "CREATE_ENV=Would you like to create 'p309' (Python 3.9) now? (Y/N): "
if /i not "%CREATE_ENV%"=="Y" (
    echo [INFO] Skipping environment creation.
    exit /b 1
)

echo [STEP] Creating Conda environment 'p309' with Python 3.9...
call conda create -n p309 python=3.9 -y
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to create Conda environment 'p309'.
    exit /b 1
)

echo [STEP] Activating newly created environment 'p309'...
call conda activate p309
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Created 'p309', but failed to activate it.
    exit /b 1
)

echo [OK] 'p309' created and active.
exit /b 0

:DO_SETUP_PATHS
echo.
echo [STEP] Locating 'assetto_corsa_gym' and installing editable packages...

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

:: 1. Install assetto_corsa_gym in editable mode (avoids PYTHONPATH namespace clashes)
set "AC_GYM_DIR="
if exist "%ROOT%\src\assetto_corsa_gym\assetto_corsa_gym\setup.py" (
    set "AC_GYM_DIR=%ROOT%\src\assetto_corsa_gym\assetto_corsa_gym"
) else if exist "%ROOT%\src\assetto_corsa_gym\setup.py" (
    set "AC_GYM_DIR=%ROOT%\src\assetto_corsa_gym"
) else if exist "%ROOT%\..\assetto_corsa_gym\setup.py" (
    set "AC_GYM_DIR=%ROOT%\..\assetto_corsa_gym"
) else (
    echo [INFO] Could not auto-locate 'assetto_corsa_gym\setup.py'.
    set /p "AC_GYM_DIR=Please paste the full path to the assetto_corsa_gym folder: "
)

if "!AC_GYM_DIR:~-1!"=="\" set "AC_GYM_DIR=!AC_GYM_DIR:~0,-1!"

if exist "!AC_GYM_DIR!\setup.py" (
    echo [STEP] Installing assetto_corsa_gym from "!AC_GYM_DIR!"...
    call pip install -e "!AC_GYM_DIR!"
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Editable install failed for assetto_corsa_gym.
        exit /b 1
    )
) else (
    echo [ERROR] setup.py not found in "!AC_GYM_DIR!". Skipping.
)

:: 2. Register discor & AssettoCorsaPlugin via a dedicated .pth file
set "DISCOR_PARENT=%ROOT%\src\assetto_corsa_gym\algorithm"
set "AC_PLUGIN_PARENT=%ROOT%\src\assetto_corsa_gym\assetto_corsa_gym"
python -c "import site, os; p = os.path.join(site.getsitepackages()[-1], 'discor_path.pth'); f = open(p, 'w'); [f.write(x + '\n') for x in [r'!DISCOR_PARENT!', r'!AC_PLUGIN_PARENT!'] if os.path.isdir(x)]; f.close(); print('[OK] Wrote:', p)"

:: 3. Remove any legacy PYTHONPATH / .pth hacks from earlier setups
call conda env config vars unset PYTHONPATH -n p309 >nul 2>&1
python -c "import site, os; p = os.path.join(site.getsitepackages()[-1], 'activecar_paths.pth'); os.remove(p) if os.path.exists(p) else None"

echo [OK] Package path setup complete.
exit /b 0

:DO_INSTALL_DEPS
echo.
echo [STEP] Select your hardware backend for PyTorch:
echo.
echo   [1] NVIDIA GPU  (CUDA 12.1 - PyTorch 2.5.1+cu121)
echo   [2] CPU Only    (Standard PyTorch - works on any machine)
echo   [3] AMD / Intel GPU via DirectML (Windows DX12 - experimental)
echo.
set /p "HW_CHOICE=Enter choice [1-3] (default 2): "
if "%HW_CHOICE%"=="" set "HW_CHOICE=2"

echo.
echo [STEP] Installing / Upgrading base dependencies...
call pip install --upgrade "typing-extensions>=4.8.0"

if "%HW_CHOICE%"=="1" (
    echo [STEP] Installing PyTorch 2.5.1 with CUDA 12.1...
    call pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    if !ERRORLEVEL! neq 0 (
        echo [WARNING] CUDA 12.1 install failed. Falling back to CPU-only PyTorch...
        call pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    )
) else if "%HW_CHOICE%"=="3" (
    echo [STEP] Installing PyTorch with DirectML backend...
    call pip install torch-directml
    if !ERRORLEVEL! neq 0 (
        echo [WARNING] DirectML install failed. Falling back to CPU-only PyTorch...
        call pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    )
) else (
    echo [STEP] Installing CPU-only PyTorch 2.5.1...
    call pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
)

echo [STEP] Pinning pip==24.0 for gym==0.21.0 compatibility...
python -m pip install "pip==24.0"

echo [STEP] Installing pinned RL/CV and capture dependencies...
call pip install "numpy==1.23.3" "pandas<2.1" "opencv-python<4.10" "gym==0.21.0" omegaconf
call pip install mss pygetwindow matplotlib ipykernel ipympl ipywidgets

echo [OK] Package setup complete.
exit /b 0


:DO_SETUP_KERNEL
echo.
echo [STEP] Registering Jupyter kernel 'p309'...
python -m ipykernel install --user --name p309 --display-name "Python (p309)"
if %ERRORLEVEL% equ 0 (
    echo [OK] Jupyter kernel successfully installed.
) else (
    echo [WARNING] Jupyter kernel installation failed.
)
exit /b 0


:DO_RUN_TEST
echo.
echo [STEP] Re-activating p309...
call conda activate p309

echo [STEP] Executing verification test in Python...
python -c "import torch, gym, cv2, mss, pygetwindow, omegaconf, discor; from AssettoCorsaEnv.ac_client import Client; print('\n===================================================\n[SUCCESS] AssettoCorsaEnv and all modules loaded!\n===================================================')"
if %ERRORLEVEL% neq 0 (
    echo.
    echo [FAIL] Verification test encountered an error.
) else (
    echo.
    echo [OK] Verification test passed completely.
)
exit /b 0

:PAUSE_MENU
echo.
echo Press any key to return to the menu...
pause >nul
goto MENU

:EXIT_SCRIPT
echo Exiting setup wizard.
exit /b 0