import torch
import torch.nn as nn
import torch.nn.functional as F


block_size = 256    # 上下文窗口：一次最多看前面 256 个字
n_embd = 256        # 每个字的特征维度
n_layer = 6         # 注意力层数
num_heads = 8       # 注意力头数
batch_size = 8      # 每批题目数
max_steps = 6000    # 训练步数
lr = 1e-3           # 学习率


device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🚀 当前使用计算设备: {device}")

with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

if len(text) <= block_size:
    raise ValueError(f"⚠️ data.txt 目前只有 {len(text)} 字，必须大于 block_size ({block_size}) 才能切题训练！")

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
vocab_size = len(chars)
print(f"📖 读取 data.txt：共 {len(text)} 字，词表大小 {vocab_size}")

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

def get_batch(batch_size=batch_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y

class Block(nn.Module):
    def __init__(self, n_embd, num_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, num_heads=num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, n_embd * 4),
            nn.GELU(),
            nn.Linear(n_embd * 4, n_embd),
        )

    def forward(self, x, mask):
        x_norm = self.ln1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, n_layer, num_heads):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, num_heads) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos

        mask = torch.triu(torch.ones(T, T, device=idx.device) * float('-inf'), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_f(x)
        return self.lm_head(x)

brain = MiniGPT(vocab_size, n_embd, block_size, n_layer, num_heads).to(device)
total_params = sum(p.numel() for p in brain.parameters())
print(f"🧠 模型参数总量: {total_params:,} 个 ({total_params/1e6:.2f}M)")

optimizer = torch.optim.AdamW(brain.parameters(), lr=lr)

for step in range(max_steps):
    xb, yb = get_batch()
    logits = brain(xb)
    B, T, C = logits.shape
    loss = F.cross_entropy(logits.view(B * T, C), yb.view(B * T))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"第 {step} 步 | 误差: {loss.item():.4f}")


checkpoint = {
    "model_state": brain.state_dict(),
    "stoi": stoi,
    "itos": itos,
    "vocab_size": vocab_size,
    "n_embd": n_embd,
    "block_size": block_size,
    "n_layer": n_layer,
    "num_heads": num_heads,
}
torch.save(checkpoint, "model.pth")
print("✅ 升级版 MiniGPT 训练完成！已保存到 model.pth")