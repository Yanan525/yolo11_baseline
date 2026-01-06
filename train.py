from ultralytics import YOLO
from pathlib import Path

def main():
    # 当前脚本所在目录
    root = Path(__file__).resolve().parent

    # baseline/data.yaml 的路径
    data_yaml = root / 'baseline' / 'data.yaml'
    print("使用的数据配置文件：", data_yaml)

    # 1. 选择 YOLO11 模型
    # 轻一点：yolo11n.pt；标准：yolo11s.pt；大一点：yolo11m.pt
    model = YOLO('yolo11s.pt')   # 先用 s 版本比较稳妥

    # 2. 开始训练
    model.train(
        data=str(data_yaml),
        epochs=100,          # 轮数，你可以先改成 10 试跑
        imgsz=640,           # 分辨率
        batch=16,            # 显存不够就改小一点
        device=0,            # GPU 编号，没有 GPU 可以写 'cpu'
        workers=2,
        project='runs_uav',      # 结果主目录
        name='yolo11_baseline'   # 子目录名
    )

if __name__ == '__main__':
    main()