点击此链接体验创空间网页版模型训练：https://www.modelscope.cn/studios/ZHANGChamber/Your-own-trained-model
Click this link to experience the web-based training model：https://www.modelscope.cn/studios/ZHANGChamber/Your-own-trained-model





MiniGPT 本地部署与使用说明
这是一个基于 PyTorch 实现的字符级微型语言模型（MiniGPT）。没有调用任何预训练大模型，也没有复杂的框架封装，整个模型结构、训练循环和对话生成逻辑都在 train.py 和 chat.py 这两个文件里。你可以往 data.txt 里放自己的文本语料，从零训练一个几百万参数的本地小模型，并在终端里和它对话。

一、文件说明
train.py   训练脚本。读取 data.txt，训练完成后在当前目录生成 model.pth
chat.py    对话脚本。加载 model.pth 进行交互，内置防复读和防反问逻辑
data.txt   训练语料（纯文本 UTF-8 编码，总字数必须大于 block_size，默认 256）
data_(...).txt   作者自创开源数据库，运行读取时更名为data.txt即可正常读取

二、环境准备与安装
1. 获取代码
打开终端，运行：
git clone https://github.com/zhangjingcong140-ux/Your-own-trained-model.git
cd Your-own-trained-model
2. 创建并激活 Python 虚拟环境（建议 Python 3.9 - 3.12）
macOS / Linux：
python3 -m venv .venv
source .venv/bin/activate
Windows（PowerShell）：
python -m venv .venv
.venv\Scripts\activate
3. 安装 PyTorch
macOS（Apple Silicon M1/M2/M3/M4 芯片，脚本会自动调用 MPS 加速）：
pip install torch
Windows / Linux（有 NVIDIA 显卡，以 CUDA 12.1 为例）：
pip install torch --index-url https://download.pytorch.org/whl/cu121
Windows / Linux（纯 CPU 运行）：
pip install torch --index-url https://download.pytorch.org/whl/cpu

三、快速开始
1. 准备语料
打开 data.txt，写入你想让模型学习的文本（UTF-8 编码，字数必须大于 256）。
如果想训练问答对话，建议采用以下格式：
问：你好
答：你好，有什么想聊的？
问：你今天过得怎么样
答：还不错，一直在学习你给我的语料。
2. 训练模型
在终端运行：
python train.py
终端会打印计算设备、模型参数总量以及每 100 步的误差（Loss）。训练完成后会在当前目录生成 model.pth。
3. 开始对话
在终端运行：
python chat.py
聊天时可用的指令：
/稳   切换到稳重模式，更精准调用训练语料里的内容
/活   切换到活泼模式，回答更有变化、不容易复读
q     退出程序

四、默认超参数说明（可在 train.py 顶部修改）
block_size = 256   上下文窗口：一次最多看前面 256 个字
n_embd = 256       每个字的特征维度
n_layer = 6        注意力层数
num_heads = 8      注意力头数
batch_size = 8     每批训练样本数
max_steps = 6000   训练总步数
lr = 1e-3          学习率（AdamW）

五、常见问题
1. 报错 data.txt 目前只有 XX 字，必须大于 block_size (256)
训练时按 256 个字一段来切分数据，往 data.txt 里多加点字再运行即可。
2. 运行 chat.py 提示找不到 model.pth
需要先完整运行一次 python train.py，生成 model.pth 后才能开始对话。
3. Windows / Linux 有 NVIDIA 显卡，但 train.py 显示使用 cpu
原版 train.py 默认只检测了 mps 和 cpu，如需在训练时启用 CUDA，可以把 train.py 里设置 device 的那一行改成：
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
4. 回复出现乱码或胡言乱语
字符级模型需要足够的训练步数和格式统一的语料。纯 CPU 训练较慢时，可以把 n_layer 或 n_embd 改小一点加快测试。


MiniGPT — Local Setup & User Guide
MiniGPT is a character-level miniature language model built with PyTorch. It uses no pretrained models and no bloated frameworks—the entire model architecture, training loop, and chat generation logic live inside just two files: train.py and chat.py. Drop your own text into data.txt, train a multi-million-parameter model from scratch on your machine, and chat with it right in the terminal.

1. File Overview
train.py   Training script. Reads data.txt and outputs model.pth in the current directory once training finishes.
chat.py    Chat script. Loads model.pth for interactive conversations, with built-in anti-repetition and reverse-question filtering.
data.txt   Training corpus (plain UTF-8 text; total character count must exceed block_size, which defaults to 256).
data_(...).txt   The author created the open source database by himself. When running and reading, you should rename it to data.txt and  it can be read normally.

2. Setup & Installation
1) Clone the repository
Open your terminal and run:
git clone https://github.com/zhangjingcong140-ux/Your-own-trained-model.git
cd Your-own-trained-model
2) Create and activate a Python virtual environment (Python 3.9–3.12 recommended)
macOS / Linux:
python3 -m venv .venv
source .venv/bin/activate
Windows (PowerShell):
python -m venv .venv
.venv\Scripts\activate
3) Install PyTorch
macOS (Apple Silicon M1/M2/M3/M4—the script automatically uses MPS acceleration):
pip install torch
Windows / Linux (with an NVIDIA GPU, using CUDA 12.1 as an example):
pip install torch --index-url https://download.pytorch.org/whl/cu121
Windows / Linux (CPU only):
pip install torch --index-url https://download.pytorch.org/whl/cpu

3. Quick Start
1) Prepare your data
Open data.txt and add the text you want the model to learn from (UTF-8 encoded, more than 256 characters).
For Q&A-style chat, use this format (keep the exact Chinese prefixes if you haven't modified chat.py):
问：你好
答：你好，有什么想聊的？
问：你今天过得怎么样
答：还不错，一直在学习你给我的语料。
2) Train the model
Run in your terminal:
python train.py
The terminal will print the active device, total parameter count, and loss every 100 steps. When training finishes, model.pth will be saved in the current directory.
3) Start chatting
Run in your terminal:
python chat.py
Available chat commands:
/稳   Switch to Steady Mode (more faithful to your training data)
/活   Switch to Creative Mode (more varied replies, less repetition)
q     Quit the program

4. Default Hyperparameters (Editable at the top of train.py)
block_size = 256   Context window: max number of preceding characters the model sees at once
n_embd = 256       Embedding dimension per character
n_layer = 6        Number of attention layers
num_heads = 8      Number of attention heads
batch_size = 8     Number of training samples per batch
max_steps = 6000   Total training steps
lr = 1e-3          Learning rate (AdamW)

5. Troubleshooting & FAQ
1) Error: data.txt only has XX characters; it must be longer than block_size (256)
Training slices data into chunks of 256 characters. Add more text to data.txt and run the script again.
2) chat.py says model.pth cannot be found
Make sure to run python train.py first to generate model.pth before starting a chat.
3) train.py uses CPU even though you have an NVIDIA GPU on Windows / Linux
By default, train.py only checks for MPS and CPU. To enable CUDA during training, replace the device line in train.py with:
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
4) Replies look garbled or nonsensical
Character-level models need enough training steps and consistently formatted data to make sense. If CPU training feels too slow for testing, lower n_layer or n_embd to speed things up.
