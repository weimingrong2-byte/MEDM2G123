"""
MedM2G 文本–X 线多阶段训练入口。

示例:
  python train_text_xray.py --config configs/text_xray_train.yaml --smoke_steps 2
"""

from medm2g.training.phase_trainer import main

if __name__ == "__main__":
    main()
