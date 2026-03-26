import os
from abc import ABC, abstractmethod
from typing import Optional
import torch


class Callback(ABC):
    @abstractmethod
    def __call__(self, trainer):
        pass


class LossLogger(Callback):
    def __init__(self, log_interval: int = 10):
        self.log_interval = log_interval

    def __call__(self, trainer):
        if trainer.iter_num % self.log_interval == 0:
            print(f"iter_dt {trainer.iter_dt * 1000:.2f}ms; iter {trainer.iter_num}: train loss {trainer.loss:.5f}")


class ModelCheckpoint(Callback):
    def __init__(
        self,
        save_dir: str,
        save_interval: int = 500,
        save_best_only: bool = True,
    ):
        self.save_dir = save_dir
        self.save_interval = save_interval
        self.save_best_only = save_best_only
        self.best_loss = float('inf')

    def __call__(self, trainer):
        if trainer.iter_num % self.save_interval == 0:
            os.makedirs(self.save_dir, exist_ok=True)

            if not self.save_best_only:
                path = os.path.join(self.save_dir, f"model_iter_{trainer.iter_num}.pt")
                trainer.save_checkpoint(path, {'iter_num': trainer.iter_num, 'loss': trainer.loss})
                print(f"Saved checkpoint: {path}")

            if trainer.loss < self.best_loss:
                self.best_loss = trainer.loss
                path = os.path.join(self.save_dir, "model_best.pt")
                trainer.save_checkpoint(path, {'iter_num': trainer.iter_num, 'loss': trainer.loss})
                print(f"Saved best model: {path}")


class SampleGenerator(Callback):
    def __init__(
        self,
        dataset,
        save_dir: str,
        sample_interval: int = 500,
        prompt: str = "",
        max_new_tokens: int = 500,
        temperature: float = 1.0,
        do_sample: bool = True,
        top_k: int = 10,
    ):
        self.dataset = dataset
        self.save_dir = save_dir
        self.sample_interval = sample_interval
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.top_k = top_k

    def __call__(self, trainer):
        if trainer.iter_num % self.sample_interval == 0:
            trainer.model.eval()
            with torch.no_grad():
                x = self.dataset.encode(self.prompt).unsqueeze(0).to(trainer.device)
                y = trainer.model.generate(
                    x,
                    self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=self.do_sample,
                    top_k=self.top_k,
                )[0]
                completion = self.dataset.decode(y)
                print(f"\n--- Sample at iter {trainer.iter_num} ---")
                print(completion)
                print("--- End sample ---\n")

                os.makedirs(self.save_dir, exist_ok=True)
                sample_path = os.path.join(self.save_dir, f"sample_iter_{trainer.iter_num}.txt")
                with open(sample_path, 'w') as f:
                    f.write(completion)

            trainer.model.train()
