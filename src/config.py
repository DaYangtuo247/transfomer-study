from pathlib import Path

import torch


class Config:
    """
    配置类：统一存储模型、训练、数据、推理相关配置

    超参数说明：
    - d_model: 模型隐藏维度，同时决定词向量维度
    - n_heads: 多头注意力头数，d_model 必须能被 n_heads 整除
    - n_layers: encoder / decoder 的层数
    - d_ff: 前馈网络隐藏层维度，通常设置为 d_model 的 4 倍左右
    - max_seq_len: 训练时句子的最大 token 长度
    - dropout: dropout 比例，用于缓解过拟合
    """

    # ======================== 全局路径 ========================
    root_dir = Path(__file__).resolve().parents[1]          # 项目根目录
    data_dir = root_dir / "data"                            # 数据目录
    outputs_dir = root_dir / "outputs"                      # 可视化输出目录
    history_path = outputs_dir / "training_history.json"    # 训练历史保存路径
    checkpoint_path = root_dir / "checkpoint.pt"            # 常规 checkpoint 保存路径
    best_checkpoint_path = root_dir / "checkpoint_best.pt"  # 最优 checkpoint 保存路径

    # ======================== 数据路径 ========================
    bpe_model_path = data_dir / "spm" / "bpe.model"     # SentencePiece tokenizer 模型路径
    train_en_path = data_dir / "raw" / "small_train.en" # 英文训练集路径
    train_zh_path = data_dir / "raw" / "small_train.zh" # 中文训练集路径
    valid_en_path = data_dir / "raw" / "valid.en"       # 英文验证集路径
    valid_zh_path = data_dir / "raw" / "valid.zh"       # 中文验证集路径

    # ======================== 设备 / 性能配置 ========================
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 训练设备
    num_workers = 8                                      # DataLoader worker 数量
    pin_memory = torch.cuda.is_available()               # GPU 训练时加速数据搬运
    tf32 = True                                          # 是否启用 TF32
    mixed_precision = torch.cuda.is_available()          # 是否启用混合精度训练
    compile_model = False                                # 是否使用 torch.compile

    # ======================== 模型架构参数 ========================
    d_model = 384                                        # 模型隐藏维度
    n_heads = 6                                          # 多头注意力头数，384 可被 6 整除
    n_layers = 4                                         # encoder / decoder 层数
    d_ff = 1536                                          # FFN 隐藏层维度，通常为 d_model 的 4 倍
    max_seq_len = 96                                     # 最大序列长度
    dropout = 0.1                                        # dropout 比例
    share_embeddings = True                              # 是否共享 src/tgt embedding 和输出层权重

    # ======================== 训练参数 ========================
    batch_size = 128                                     # 每个 batch 的样本数
    grad_accum_steps = 1                                 # 梯度累积步数
    num_epochs = 10                                      # 训练轮数
    max_steps = None                                     # 每轮最大训练步数，None 表示完整跑完
    learning_rate = 3e-4                                 # 初始学习率
    weight_decay = 0.01                                  # AdamW 权重衰减
    betas = (0.9, 0.98)                                  # AdamW beta 参数
    eps = 1e-9                                           # AdamW 数值稳定项
    warmup_steps = 4000                                  # 学习率 warmup 步数，小模型收敛可适当缩短
    grad_clip = 1.0                                      # 梯度裁剪阈值
    label_smoothing = 0.1                                # label smoothing 比例
    save_every_epoch = True                              # 每轮结束后是否保存 checkpoint

    # ======================== 推理参数 ========================
    model_path = best_checkpoint_path                     # 推理默认加载的模型路径
    decode_max_len = 128                                 # 推理时最大生成长度
    temperature = 0.0                                    # 采样温度，0 表示 greedy
    top_k = 10                                           # top-k 采样范围，None 表示不截断

    @classmethod
    def print_config(cls):
        """打印当前核心配置。"""
        print("=" * 60)
        print("Transformer 配置参数")
        print("=" * 60)
        print(f"d_model: {cls.d_model}")
        print(f"n_heads: {cls.n_heads}")
        print(f"n_layers: {cls.n_layers}")
        print(f"d_ff: {cls.d_ff}")
        print(f"max_seq_len: {cls.max_seq_len}")
        print(f"dropout: {cls.dropout}")
        print(f"batch_size: {cls.batch_size}")
        print(f"grad_accum_steps: {cls.grad_accum_steps}")
        print(f"num_epochs: {cls.num_epochs}")
        print(f"learning_rate: {cls.learning_rate}")
        print(f"warmup_steps: {cls.warmup_steps}")
        print(f"device: {cls.device}")
        print(f"temperature: {cls.temperature}")
        print(f"top_k: {cls.top_k}")
        print("=" * 60)
