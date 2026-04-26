# ============================================================================
# Transformer 模型核心组件
# 包含：Padding/Causal Mask、多头注意力、前馈网络、编码器层、解码器层、
#      位置编码、完整 Transformer 模型
#
# 本文件实现的是 Encoder-Decoder 架构，可用于序列到序列任务。
# 代码中张量形状约定：
# - B: batch size（批大小）
# - T / Tq / Tk: 序列长度
# - D: d_model（模型维度）
# - H: num_heads（注意力头数）
# - d_k: 每个注意力头的维度，即 d_model / num_heads
# ============================================================================

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def create_padding_mask(seq, pad_id):
    """
    创建 Padding Mask（填充掩码）

    为什么需要 padding mask？
    - 同一个 batch 内的句子长度通常不同，会用 pad_id 补齐
    - 注意力不应该关注这些填充位置
    - mask 中非填充位置为 True，填充位置为 False

    Args:
        seq: token 序列 [B, T]
        pad_id: padding token 的 id

    Returns:
        填充掩码 [B, 1, 1, T]

    这个形状可以广播到注意力分数 [B, H, Tq, Tk]。
    常用于：
    - Encoder self-attention
    - Decoder cross-attention
    """
    return (seq != pad_id).unsqueeze(1).unsqueeze(2)


def create_causal_mask(size):
    """
    创建 Causal Mask（因果掩码 / 下三角掩码）

    为什么需要 causal mask？
    - 解码器做自回归生成时，当前位置不能看到未来 token
    - 位置 i 只能关注位置 0 到 i

    Args:
        size: 目标序列长度

    Returns:
        因果掩码 [1, 1, size, size]

    示例：
        size = 4 时，允许关注的位置类似：
        [[1, 0, 0, 0],
         [1, 1, 0, 0],
         [1, 1, 1, 0],
         [1, 1, 1, 1]]
    """
    mask = torch.tril(torch.ones(size, size)).bool()
    return mask.unsqueeze(0).unsqueeze(0)


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制 (Multi-Head Attention)

    核心公式：
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V

    多头注意力的意义：
    - 将 d_model 拆成多个子空间，每个头独立学习一种注意力模式
    - 有的头可能关注局部词，有的头可能关注长距离依赖
    - 最后再把所有头拼接回 d_model 维度

    计算流程：
    1. 对 Q、K、V 做线性映射
    2. reshape 成多个 attention head
    3. 计算缩放点积注意力
    4. 对注意力权重做 dropout
    5. 加权求和并拼接所有头
    6. 通过输出线性层
    """

    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        初始化多头注意力

        Args:
            d_model: 模型维度
            num_heads: 注意力头数
            dropout: 注意力权重上的 dropout 比率
        """
        super().__init__()

        # d_model 必须能被头数整除，才能平均分给每个头。
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q、K、V 的线性变换层。
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

        # 多头拼接后的输出线性层。
        self.out = nn.Linear(d_model, d_model)

        # 标准 Transformer 中，softmax 后的注意力权重通常会接 dropout。
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None, return_attn=False):
        """
        前向传播

        Args:
            Q: Query 输入 [B, Tq, D]
            K: Key 输入 [B, Tk, D]
            V: Value 输入 [B, Tk, D]
            mask: 注意力掩码，可为 [B, 1, T, T] 或 [B, 1, 1, T]
            return_attn: 是否返回注意力权重，供可视化使用

        Returns:
            当 return_attn=False:
                多头注意力输出 [B, Tq, D]
            当 return_attn=True:
                (多头注意力输出 [B, Tq, D], 注意力权重 [B, H, Tq, Tk])
        """
        B, Tq, D = Q.size()
        _, Tk, _ = K.size()
        _, Tv, _ = V.size()

        # 1. 线性映射，仍保持 [B, T, D] 形状。
        Q = self.Wq(Q)
        K = self.Wk(K)
        V = self.Wv(V)

        # 2. 拆分为多个注意力头：
        # [B, T, D] -> [B, T, H, d_k] -> [B, H, T, d_k]
        Q = Q.view(B, Tq, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, Tk, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, Tv, self.num_heads, self.d_k).transpose(1, 2)

        # 3. 计算注意力分数：QK^T / sqrt(d_k)
        # scores: [B, H, Tq, Tk]
        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)

        # 4. 应用 mask。
        # 被 mask 的位置设置为负无穷，softmax 后概率接近 0。
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 5. softmax 得到注意力权重。
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # 6. 用注意力权重对 V 加权求和。
        # out: [B, H, Tq, d_k]
        out = attn @ V

        # 7. 合并多头：
        # [B, H, Tq, d_k] -> [B, Tq, H, d_k] -> [B, Tq, D]
        out = out.transpose(1, 2).contiguous().view(B, Tq, D)

        # 8. 输出线性变换。
        out = self.out(out)

        # 可视化支持：按需返回注意力权重，默认不改变训练输出。
        if return_attn:
            return out, attn

        return out


class FeedForward(nn.Module):
    """
    位置前馈网络 (Position-wise Feed-Forward Network)

    结构：
        Linear(d_model -> d_ff) -> GELU -> Dropout -> Linear(d_ff -> d_model)

    特点：
    - 对序列中每个位置独立应用同一组参数
    - 不混合不同 token 的信息，token 之间的信息混合由 attention 完成
    - 提供非线性表达能力
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        初始化前馈网络

        Args:
            d_model: 输入和输出维度
            d_ff: 中间隐藏层维度
            dropout: dropout 比率
        """
        super().__init__()

        # 使用 GELU 作为激活函数，是现代 Transformer 中常见选择。
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量 [B, T, D]

        Returns:
            前馈网络输出 [B, T, D]
        """
        return self.net(x)


class EncoderLayer(nn.Module):
    """
    编码器层 (Encoder Layer)

    每层包含两个子层：
    1. 多头自注意力 (self-attention)
    2. 位置前馈网络 (FeedForward)

    本实现采用 Pre-LN 结构：
    - 先 LayerNorm，再进入子层
    - 子层输出经过 Dropout 后与 residual 相加

    Pre-LN 的优点：
    - 训练更稳定
    - 深层模型中梯度更容易传播
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        初始化编码器层

        Args:
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: 前馈网络隐藏层维度
            dropout: dropout 比率
        """
        super().__init__()

        # 编码器自注意力：Q、K、V 都来自同一个输入 x。
        self.attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)

        # 两个子层各自使用一个 LayerNorm。
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # 每个子层输出后接 dropout，再做残差连接。
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        """
        前向传播

        Args:
            x: 编码器输入 [B, src_len, D]
            src_mask: 源序列 padding mask [B, 1, 1, src_len]

        Returns:
            编码器层输出 [B, src_len, D]
        """
        residual = x

        # 1. 多头自注意力 + 残差连接。
        # 这里是 Pre-LN：先归一化，再送入 attention。
        attn_out = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), src_mask)
        x = residual + self.dropout1(attn_out)
        residual = x

        # 2. 前馈网络 + 残差连接。
        ffn_out = self.ffn(self.norm2(x))
        x = residual + self.dropout2(ffn_out)

        return x


class DecoderLayer(nn.Module):
    """
    解码器层 (Decoder Layer)

    每层包含三个子层：
    1. Masked Self-Attention：目标序列内部注意力，不能看未来
    2. Cross-Attention：Query 来自解码器，Key/Value 来自编码器输出
    3. FeedForward：逐位置前馈网络

    同样采用 Pre-LN：
    LayerNorm -> 子层 -> Dropout -> Residual
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        初始化解码器层

        Args:
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: 前馈网络隐藏层维度
            dropout: dropout 比率
        """
        super().__init__()

        # 解码器 masked self-attention。
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        # 编码器-解码器 cross-attention。
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)

        # 三个子层对应三个 LayerNorm。
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # 三个子层：masked self-attention / cross-attention / FFN。
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, src_mask=None, return_cross_attn=False):
        """
        前向传播

        Args:
            x: 解码器输入 [B, tgt_len, D]
            memory: 编码器输出 [B, src_len, D]
            tgt_mask: 目标序列 mask，通常结合 padding mask 和 causal mask
            src_mask: 源序列 padding mask，用于 cross-attention
            return_cross_attn: 是否返回 cross-attention 权重，供可视化使用

        Returns:
            当 return_cross_attn=False:
                解码器层输出 [B, tgt_len, D]
            当 return_cross_attn=True:
                (解码器层输出 [B, tgt_len, D],
                 cross-attention 权重 [B, H, tgt_len, src_len])
        """
        residual = x

        # 1. Masked self-attention。
        # Q、K、V 都来自目标序列；tgt_mask 防止看到未来 token。
        norm_x = self.norm1(x)
        self_attn_out = self.self_attn(norm_x, norm_x, norm_x, tgt_mask)
        x = residual + self.dropout1(self_attn_out)
        residual = x

        # 2. Cross-attention。
        # Query 来自解码器，Key 和 Value 来自编码器 memory。
        norm_x = self.norm2(x)

        # 可视化支持：按需暴露 cross-attention 权重。
        if return_cross_attn:
            cross_attn_out, cross_attn = self.cross_attn(
                Q=norm_x,
                K=memory,
                V=memory,
                mask=src_mask,
                return_attn=True,
            )
        else:
            cross_attn_out = self.cross_attn(
                Q=norm_x,
                K=memory,
                V=memory,
                mask=src_mask
            )
            cross_attn = None
        x = residual + self.dropout2(cross_attn_out)
        residual = x

        # 3. 位置前馈网络。
        ffn_out = self.ffn(self.norm3(x))
        x = residual + self.dropout3(ffn_out)

        # 默认只返回张量；可视化时额外返回注意力权重。
        if return_cross_attn:
            return x, cross_attn

        return x


class PositionalEncoding(nn.Module):
    """
    位置编码 (Positional Encoding)

    为什么需要位置编码？
    - Transformer 的自注意力本身对顺序不敏感
    - 位置编码将 token 的位置信息注入 embedding
    - 这样模型才能区分“我爱你”和“你爱我”这类顺序不同的序列

    使用正弦/余弦函数生成固定位置编码：
        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    其中：
    - pos: token 在序列中的位置
    - i: 维度索引
    - d_model: 模型维度
    """

    def __init__(self, d_model, max_len=5000):
        """
        初始化位置编码

        Args:
            d_model: 模型维度
            max_len: 支持的最大序列长度
        """
        super().__init__()

        # pe: [max_len, d_model]
        pe = torch.zeros(max_len, d_model)

        # position: [max_len, 1]，表示每个 token 的位置索引。
        position = torch.arange(0, max_len).unsqueeze(1)

        # div_term 对应公式中的 10000^(2i / d_model) 的倒数。
        # 使用 exp/log 写法数值上更稳定。
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        # 偶数维使用 sin，奇数维使用 cos。
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 增加 batch 维度，方便和输入 [B, T, D] 广播相加。
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]

        # 注册为 buffer：
        # - 不参与梯度更新
        # - 会跟随模型保存和加载
        # - 会随模型迁移到 GPU/CPU
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        前向传播：给输入 embedding 加上位置编码

        Args:
            x: 输入张量 [B, T, D]

        Returns:
            加入位置编码后的张量 [B, T, D]
        """
        pe = cast(Tensor, self.pe)
        return x + pe[:, :x.size(1)]


class Transformer(nn.Module):
    """
    完整 Transformer 模型

    模型结构：
    - 源序列 embedding + 位置编码
    - 多层 EncoderLayer
    - 目标序列 embedding + 位置编码
    - 多层 DecoderLayer
    - 输出线性层，将解码器输出映射到目标词表大小

    本实现特点：
    - Encoder 和 Decoder 使用独立 embedding
    - 支持 share_embeddings=True 时共享 embedding / 输出层权重
    - 支持 return_attn=True 返回最后一层 decoder cross-attention，便于可视化
    """

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size=None,
        d_model=256,
        num_heads=4,
        d_ff=1024,
        num_layers=2,
        dropout=0.1,
        share_embeddings=False,
    ):
        """
        初始化 Transformer

        Args:
            src_vocab_size: 源语言词表大小
            tgt_vocab_size: 目标语言词表大小；为 None 时默认等于源词表大小
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: 前馈网络隐藏层维度
            num_layers: 编码器层数和解码器层数
            dropout: dropout 比率
            share_embeddings: 是否共享源/目标 embedding 和输出层权重
        """
        super().__init__()

        if tgt_vocab_size is None:
            tgt_vocab_size = src_vocab_size

        self.d_model = d_model

        # Encoder / Decoder 各自的词嵌入层。
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 共享同一个正弦位置编码模块。
        self.pos_encoding = PositionalEncoding(d_model)
        self.embedding_dropout = nn.Dropout(dropout)

        # 编码器层堆叠。
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])

        # 解码器层堆叠。
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])

        # 最终 LayerNorm。
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)

        # 输出层：把 decoder hidden states 映射到目标词表 logits。
        self.fc_out = nn.Linear(d_model, tgt_vocab_size, bias=False)

        # 权重共享：
        # 当源词表和目标词表相同，可以让输入 embedding 与输出投影共用参数。
        if share_embeddings and src_vocab_size == tgt_vocab_size:
            self.tgt_embedding.weight = self.src_embedding.weight
            self.fc_out.weight = self.tgt_embedding.weight

        self._reset_parameters()

    def _reset_parameters(self):
        """
        参数初始化

        对维度大于 1 的参数使用 Xavier Uniform 初始化。
        位置编码 pe 是 buffer，不属于 named_parameters，一般不会出现在这里。
        """
        for name, param in self.named_parameters():
            if param.dim() > 1 and "pe" not in name:
                nn.init.xavier_uniform_(param)

    def forward(self, src, tgt_input, src_mask=None, tgt_mask=None, return_attn=False):
        """
        前向传播

        Args:
            src: 源序列 token id [B, src_len]
            tgt_input: 目标输入 token id [B, tgt_len]
            src_mask: 源序列 padding mask [B, 1, 1, src_len]
            tgt_mask: 目标序列 mask [B, 1, tgt_len, tgt_len] 或可广播形状
            return_attn: 是否返回最后一层 decoder cross-attention 权重

        Returns:
            当 return_attn=False:
                logits [B, tgt_len, tgt_vocab_size]
            当 return_attn=True:
                (logits [B, tgt_len, tgt_vocab_size],
                 last_cross_attn [B, H, tgt_len, src_len])
        """
        # 1. Token embedding。
        # 标准做法会乘以 sqrt(d_model)，让 embedding 的尺度更适合后续 attention。
        scale = math.sqrt(self.d_model)
        src = self.src_embedding(src) * scale
        tgt = self.tgt_embedding(tgt_input) * scale

        # 2. 加位置编码，并做 embedding dropout。
        src = self.embedding_dropout(self.pos_encoding(src))
        tgt = self.embedding_dropout(self.pos_encoding(tgt))

        # 3. Encoder：将源序列编码成 memory。
        # memory: [B, src_len, D]
        memory = src
        for layer in self.encoder_layers:
            memory = layer(memory, src_mask)
        memory = self.encoder_norm(memory)

        # 4. Decoder：根据目标输入和 encoder memory 生成目标侧表示。
        # out: [B, tgt_len, D]
        out = tgt
        last_cross_attn = None
        for index, layer in enumerate(self.decoder_layers):
            # 可视化支持：只捕获最后一层 decoder 的 cross-attention。
            if return_attn and index == len(self.decoder_layers) - 1:
                out, last_cross_attn = layer(
                    out,
                    memory,
                    tgt_mask,
                    src_mask,
                    return_cross_attn=True,
                )
            else:
                out = layer(out, memory, tgt_mask, src_mask)
        out = self.decoder_norm(out)

        # 5. 输出层：转换为每个位置上的词表 logits。
        logits = self.fc_out(out)

        # 默认训练/推理只返回 logits；可视化时额外返回注意力权重。
        if return_attn:
            return logits, last_cross_attn

        return logits
