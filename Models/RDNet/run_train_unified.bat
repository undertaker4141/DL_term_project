@echo off
REM ============================================
REM RDNet 統一訓練腳本 (Windows Batch)
REM 整合四個資料集: 13700, Berkeley, Nature, Unaligned
REM ============================================

echo ========================================
echo    RDNet 訓練啟動
echo ========================================
echo.

REM 設定 Python 環境 (統一使用 uv run)
set PYTHON_CMD=uv run --no-sync python

REM 設定資料集基礎路徑
set BASE_DIR=d:/DL_term_project/Datasets

REM 設定訓練參數
set NAME=rdnet_unified_run1
set BATCH_SIZE=2
set EPOCHS=20
set LEARNING_RATE=0.0001
set NUM_THREADS=4
set LOAD_SIZE=256
set FINE_SIZE=224

echo [參數設定]
echo 實驗名稱: %NAME%
echo Batch Size: %BATCH_SIZE%
echo Epochs: %EPOCHS%
echo Learning Rate: %LEARNING_RATE%
echo 工作執行緒: %NUM_THREADS%
echo 資料集路徑: %BASE_DIR%
echo.

echo [開始訓練...]
echo.

%PYTHON_CMD% train_unified.py ^
    --name %NAME% ^
    --model cls_model_eval_nocls_reg ^
    --inet rdnet ^
    --base_dir %BASE_DIR% ^
    --batchSize %BATCH_SIZE% ^
    --nEpochs %EPOCHS% ^
    --lr %LEARNING_RATE% ^
    --nThreads %NUM_THREADS% ^
    --loadSize %LOAD_SIZE% ^
    --fineSize %FINE_SIZE% ^
    --real20_size 420 ^
    --if_align ^
    --no_flip ^
    --display_id 0 ^
    --num_subnet 4 ^
    --loss_col 4 ^
    --save_epoch_freq 1

echo.
echo ========================================
echo    訓練完成！
echo ========================================
echo.
echo 結果儲存於: ./experiment/%NAME%/
echo.

pause
