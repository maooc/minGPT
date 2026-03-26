"""
训练器模块
"""
import os
import time
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from utils.config import CfgNode
from utils.helpers import get_device


class Trainer:
    """
    Trainer 类封装训练、验证和 checkpoint 管理功能
    """

    @staticmethod
    def get_default_config():
        C = CfgNode()
        # 设备设置
        C.device = 'auto'
        # 数据加载器参数
        C.num_workers = 4
        C.pin_memory = True
        # 优化器参数
        C.max_iters = None
        C.max_epochs = None
        C.batch_size = 64
        C.learning_rate = 3e-4
        C.betas = (0.9, 0.95)
        C.weight_decay = 0.1
        C.grad_norm_clip = 1.0
        # 学习率调度
        C.lr_scheduler = 'none'  # 'none', 'cosine'
        C.warmup_iters = 0
        # AMP 相关
        C.use_amp = False  # 是否使用自动混合精度
        # 日志和保存
        C.log_interval = 10
        C.eval_interval = 500
        C.eval_iters = 100
        C.checkpoint_interval = 1000
        C.compile = False  # 是否使用 torch.compile
        return C

    def __init__(self, config, model, train_dataset, val_dataset=None):
        self.config = config
        self.model = model
        self.optimizer = None
        self.scaler = None
        self.lr_scheduler = None
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.callbacks = defaultdict(list)

        # 确定训练设备
        self.device = get_device(config.device)
        self.model = self.model.to(self.device)
        print("running on device", self.device)

        # 使用 torch.compile 加速（PyTorch 2.x 特性
        if config.compile:
            print("compiling the model... (takes a ~minute)")
            self.model = torch.compile(self.model)

        # 用于记录训练状态
        self.iter_num = 0
        self.epoch_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0
        self.best_val_loss = float('inf')

        # AMP GradScaler
        if config.use_amp:
            self.scaler = GradScaler(enabled=True)

    def add_callback(self, onevent: str, callback):
        self.callbacks[onevent].append(callback)

    def set_callback(self, onevent: str, callback):
        self.callbacks[onevent] = [callback]

    def trigger_callbacks(self, onevent: str):
        for callback in self.callbacks.get(onevent, []):
            callback(self)

    def save_checkpoint(self, checkpoint_path, is_best=False):
        """保存 checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'iter_num': self.iter_num,
            'epoch_num': self.epoch_num,
            'best_val_loss': self.best_val_loss,
            'config': self.config.to_dict(),
        }
        torch.save(checkpoint, checkpoint_path)
        if is_best:
            best_path = checkpoint_path.replace('.pt', '_best.pt')
            torch.save(checkpoint, best_path)
            print(f"best model saved to {best_path}")

    def load_checkpoint(self, checkpoint_path, load_optimizer=True):
        """加载 checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if load_optimizer and self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.iter_num = checkpoint.get('iter_num', 0)
        self.epoch_num = checkpoint.get('epoch_num', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"loaded checkpoint from {checkpoint_path}")

    def train_epoch(self, train_loader):
        """训练一个 epoch"""
        self.model.train()
        for batch in train_loader:
            batch = [t.to(self.device) for t in batch]
            x, y = batch

            # 前向传播和损失计算
            self.optimizer.zero_grad(set_to_none=True)

            if self.config.use_amp:
                with autocast(enabled=True):
                    logits, self.loss = self.model(x, y)
                    # 反向传播
                    self.scaler.scale(self.loss).backward()
                    if self.config.grad_norm_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_norm_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            else:
                logits, self.loss = self.model(x, y)
                self.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_norm_clip)
                self.optimizer.step()

            # 更新学习率
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            self.trigger_callbacks('on_batch_end')
            self.iter_num += 1

            tnow = time.time()
            self.iter_dt = tnow - self.iter_time
            self.iter_time = tnow

            # 日志输出
            if self.config.log_interval > 0 and self.iter_num % self.config.log_interval == 0:
                print(f"iter_dt {self.iter_dt * 1000:.2f}ms; iter {self.iter_num}: train loss {self.loss.item():.5f}")

            # 评估
            if self.config.eval_interval > 0 and self.val_dataset is not None and self.iter_num % self.config.eval_interval == 0:
                val_loss = self.evaluate()
                print(f"iter {self.iter_num}: val loss {val_loss:.5f}")
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.trigger_callbacks('on_new_best')

            # 保存 checkpoint
            if self.config.checkpoint_interval > 0 and self.iter_num % self.config.checkpoint_interval == 0:
                self.trigger_callbacks('on_checkpoint')

            # 终止条件
            if self.config.max_iters is not None and self.iter_num >= self.config.max_iters:
                break

    def run(self):
        """运行训练循环"""
        model, config = self.model, self.config

        # 设置优化器
        self.optimizer = model.configure_optimizers(config)

        # 设置学习率调度器
        if config.lr_scheduler == 'cosine':
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.max_iters if config.max_iters is not None else 10000,
                eta_min=config.learning_rate * 0.1
            )

        # 设置数据加载器
        train_loader = DataLoader(
            self.train_dataset,
            sampler=torch.utils.data.RandomSampler(
                self.train_dataset,
                replacement=True,
                num_samples=int(1e10) if config.max_epochs is None else None
            ),
            shuffle=False if config.max_epochs is None else True,
            pin_memory=config.pin_memory,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )

        self.iter_time = time.time()

        if config.max_epochs is not None:
            # 按 epoch 训练
            for epoch in range(config.max_epochs):
                self.epoch_num = epoch
                self.train_epoch(train_loader)
                if config.max_iters is not None and self.iter_num >= config.max_iters:
                    break
        else:
            # 按 iteration 训练
            self.train_epoch(train_loader)

    @torch.no_grad()
    def evaluate(self, eval_iters=None):
        """在验证集上评估"""
        self.model.eval()
        if eval_iters is None:
            eval_iters = self.config.eval_iters

        val_loader = DataLoader(
            self.val_dataset,
            shuffle=False,
            pin_memory=self.config.pin_memory,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
        )

        losses = torch.zeros(eval_iters)
        for k, batch in enumerate(val_loader):
            batch = [t.to(self.device) for t in batch]
            x, y = batch
            logits, loss = self.model(x, y)
            losses[k] = loss.item()
            if k >= eval_iters - 1:
                break

        mean_loss = losses.mean()
        self.model.train()
        return mean_loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None):
        """生成文本"""
        self.model.eval()
        generated = self.model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            top_k=top_k
        )
        self.model.train()
        return generated


class Generator:
    """
    推理生成器，用于文本生成接口
    """

    def __init__(self, model, tokenizer, device='auto'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = get_device(device)
        self.model = self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, checkpoint_path, model_cls, tokenizer, device='auto'):
        """从 checkpoint 创建生成器"""
        checkpoint = torch.load(checkpoint_path, map_location=get_device(device))
        model_config = CfgNode(**checkpoint['config']['model'])
        model = model_cls(model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        return cls(model, tokenizer, device)

    def generate_text(
        self,
        prompt,
        max_new_tokens=100,
        temperature=1.0,
        do_sample=True,
        top_k=None,
        stop_token=None
    ):
        """
        生成文本

        Args:
            prompt: 输入提示文本
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度
            do_sample: 是否采样
            top_k: top-k 采样
            stop_token: 停止生成的 token

        Returns:
            生成的文本
        """
        # 编码提示文本
        idx = self.tokenizer(prompt).to(self.device)

        # 生成
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # 如果序列上下文太长，需要裁剪到 block_size
                idx_cond = idx if idx.size(1) <= self.model.block_size else idx[:, -self.model.block_size:]
                logits, _ = self.model(idx_cond)
                logits = logits[:, -1, :] / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, top_k)
                    logits[logits < v[:, [-1]]] = -float('Inf')
                probs = torch.softmax(logits, dim=-1)
                if do_sample:
                    idx_next = torch.multinomial(probs, num_samples=1)
                else:
                    _, idx_next = torch.topk(probs, k=1, dim=-1)

                idx = torch.cat((idx, idx_next), dim=1)

                # 检查是否遇到停止 token
                if stop_token is not None and idx_next.item() == stop_token:
                    break

        # 解码生成的文本
        generated_text = self.tokenizer.decode(idx[0].cpu())
        return generated_text
