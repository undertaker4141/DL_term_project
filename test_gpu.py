import torch

def verify_setup():
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"是否能使用 CUDA: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"偵測到的顯卡: {gpu_name}")
        
        # 測試 4070 的核心功能：半精度運算 (FP16)
        # 這對 Transformer 模型 (DSIT) 的顯存優化至關重要
        a = torch.randn(1024, 1024).cuda().half()
        b = torch.randn(1024, 1024).cuda().half()
        c = torch.matmul(a, b)
        print("FP16 矩陣運算測試成功！")
    else:
        print("錯誤：無法偵測到 GPU，請檢查 NVIDIA 驅動程式。")

if __name__ == "__main__":
    verify_setup()