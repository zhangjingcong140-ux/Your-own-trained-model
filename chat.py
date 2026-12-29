import torch
import torch.nn as nn
import torch.nn.functional as F
import os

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
        self.block_size = block_size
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

def is_bad_reverse_question(text):
    """
    判断模型是否“串格式”，把训练语料里的题目直接反问给了用户。
    正常的互动反问（如“你觉得呢？”“你想聊点什么？”）会被放行。
    """
    text = text.strip()
    if not text:
        return True

    # 没有问号，属于正常陈述，直接放行
    if "？" not in text and "?" not in text:
        return False

    # 白名单：包含常见互动词，属于正常聊天反问，放行
    good_interaction_words = [
        "你认为", "你觉得", "你心里", "你想聊", "你喜欢",
        "你看好", "你支持", "你想听", "有什么", "想问的", "你呢"
    ]
    if any(w in text for w in good_interaction_words):
        return False

    # 黑名单：典型的“背题/事实查询”反问句式，拦截并重试
    bad_quiz_words = [
        "是多少", "是谁", "怎么样", "咋样", "如何", "哪个", "哪些", "哪里", "什么时候", "为什么"
    ]
    if any(w in text for w in bad_quiz_words):
        return True

    if (text.endswith("？") or text.endswith("?")) and len(text) < 24:
        return True

    return False

@torch.no_grad()
def _generate_once(model, idx, stoi, itos, max_new_tokens=120,
                   temperature=0.45, top_k=20, top_p=0.9, repetition_penalty=1.25):
    generated = []
    block_size = model.block_size

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)[:, -1, :]

        if len(generated) > 0:
            recent_tokens = set(generated[-30:])
            for token_id in recent_tokens:
                if logits[0, token_id] > 0:
                    logits[0, token_id] /= repetition_penalty
                else:
                    logits[0, token_id] *= repetition_penalty

        logits = logits / max(temperature, 1e-5)

        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')

        probs = F.softmax(logits, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            probs[indices_to_remove] = 0
            probs = probs / probs.sum(dim=-1, keepdim=True)

        idx_next = torch.multinomial(probs, num_samples=1)
        next_token_id = idx_next.item()
        next_char = itos.get(next_token_id, "")

        if next_char == '\n':
            break

        idx = torch.cat((idx, idx_next), dim=1)
        generated.append(next_token_id)

        text_so_far = "".join([itos.get(i, "") for i in generated])
        if text_so_far.endswith("问：") or text_so_far.endswith("问:"):
            return text_so_far[:-2].strip()

    return "".join([itos.get(i, "") for i in generated]).strip()

def smart_generate(model, idx, stoi, itos, max_new_tokens=120,
                   temperature=0.45, top_k=20, top_p=0.9, repetition_penalty=1.25,
                   max_retries=4):
    for attempt in range(max_retries):
        temp = temperature + attempt * 0.08
        reply = _generate_once(
            model, idx, stoi, itos,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty
        )
        if not is_bad_reverse_question(reply):
            print(reply)
            return

    print("这个问题我一时没组织好语言，你可以换个说法或更具体的问题再问我一次。")

def main():
    model_path = "model.pth"
    if not os.path.exists(model_path):
        print("⚠️ 找不到 model.pth！请先运行训练脚本生成模型。")
        return

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在加载 miniGPT ({device})...")

    checkpoint = torch.load(model_path, map_location=device)
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]
    n_embd = checkpoint["n_embd"]
    block_size = checkpoint["block_size"]
    n_layer = checkpoint["n_layer"]
    num_heads = checkpoint["num_heads"]

    model = MiniGPT(len(stoi), n_embd, block_size, n_layer, num_heads).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    temperature = 0.45
    rep_penalty = 1.25

    print("\n" + "=" * 46)
    print("  miniGPT 通用聊天已就绪！(防复读+智能防反问)")
    print("  输入 q 退出 | 输入 /稳 精准模式 | 输入 /活 发散模式")
    print("=" * 46 + "\n")

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in ["q", "quit", "exit", "退出"]:
            print("miniGPT: 拜拜，下次再聊！")
            break

        if user_input == "/稳":
            temperature, rep_penalty = 0.35, 1.3
            print("⚙️ 已切换到【稳重模式】：更精准调用训练语料里的内容。\n")
            continue
        elif user_input == "/活":
            temperature, rep_penalty = 0.75, 1.2
            print("⚙️ 已切换到【活泼模式】：更有创意，不容易复读。\n")
            continue

        prompt = f"问：{user_input}\n答："
        encoded = [stoi[c] for c in prompt if c in stoi]
        if not encoded:
            print("miniGPT: （这些字我还没在训练语料里学过呢）\n")
            continue

        idx = torch.tensor([encoded], dtype=torch.long, device=device)

        print("miniGPT: ", end="", flush=True)
        smart_generate(
            model, idx, stoi, itos,
            max_new_tokens=120,
            temperature=temperature,
            top_k=20,
            top_p=0.9,
            repetition_penalty=rep_penalty
        )
        print()

if __name__ == "__main__":
    main()