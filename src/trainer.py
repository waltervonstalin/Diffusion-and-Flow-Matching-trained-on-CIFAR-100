# trainer for both Diffusion Model and Flow Matching
# input: config, model, algorithm, train_loader
# algorithm need training_loss(model, images, labels)

import copy
import json
import shutil
from pathlib import Path

import torch
from torch import nn

class Trainer:
    def __init__(self, config, model, algorithm, train_loader):
        self.config = config
        self.model = model
        self.algorithm = algorithm
        self.train_loader = train_loader
        self.iterator = None
        self.device = next(model.parameters()).device
        self.step = 0
        
        training = config["training"]
        optimizer = config["optimizer"]
        output = config["output"]
        
        self.max_steps = training["max_steps"]
        self.accumulation = training["grad_accumulation_steps"]
        self.grad_clip = training["grad_clip"]
        self.log_every = training["log_every"]
        self.save_every = training["save_every"]
        self.conditional = config["dataset"]["conditional"]
        
        # use AdamW + constant with warmup
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr = optimizer["learning_rate"],
            betas=tuple(optimizer["betas"]),
            weight_decay=optimizer["weight_decay"]
        )
        
        warmup = config["scheduler"]["num_warmup_steps"]
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: min((step+1)/max(warmup,1),1.0),
        )
        self.precision = config["runtime"]["mixed_precision"]
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.precision == "fp16",
        )
        
        self.ema_model = None
        if config["ema"]["enabled"]:
            self.ema_model = copy.deepcopy(model).eval()
            self.ema_model.requires_grad_(False)
            
        self.run_dir = (
            Path(output["save_dir"])/config["experiment"]["name"]
        )
        self.checkpoint_dir = self.run_dir/"checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if (self.checkpoint_dir / "latest.pt").exists() and not output["resume_from_checkpoint"]:
            raise FileExistsError("Checkpoint exists. Use --resume or choose a new experiment name.")
        if output["resume_from_checkpoint"]:
            self.load_checkpoint(output["resume_from_checkpoint"])
            
    def next_batch(self):
        # start next epoch when current epoch ends
        if self.iterator is None:
            self.iterator = iter(self.train_loader)
            
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.train_loader)
            return next(self.iterator)
        
    @torch.no_grad()
    def update_ema(self):
        decay = self.config["ema"]["decay"]
        
        for average, current in zip(
            self.ema_model.parameters(),self.model.parameters()
        ):
            average.lerp_(current,1.0-decay)
            
        for average, current in zip(
            self.ema_model.buffers(), self.model.buffers()
        ):
            average.copy_(current)
            
    def train_step(self):
        # optimizer update
        self.optimizer.zero_grad(set_to_none=True)
        batches = [self.next_batch() for _ in range(self.accumulation)]
        total_images = sum(images.shape[0] for images, _ in batches)
        total_loss = 0.0
        
        for images, labels in batches:
            images = images.to(self.device)
            labels = labels.to(self.device) if self.conditional else None
            
            weight = images.shape[0]/total_images
            with torch.autocast(
                device_type=self.device.type,
                dtype=(
                    torch.float16
                    if self.precision == "fp16" else torch.bfloat16
                ),
                enabled=self.precision in ("fp16","bf16"),
            ):
                loss = self.algorithm.training_loss(self.model, images, labels)
                
            self.scaler.scale(loss*weight).backward()
            total_loss += loss.detach().float().item()*weight
            
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(
            self.model.parameters(), self.grad_clip, error_if_nonfinite=self.precision != "fp16",
        )
        
        previous_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        updated = self.scaler.get_scale() >= previous_scale
        
        if updated:
            self.step += 1
            self.scheduler.step()
            if (
                self.ema_model is not None
                and self.step % self.config["ema"]["update_every"] == 0
            ):
                self.update_ema()
        return total_loss, updated
    
    def log(self, loss, learning_rate):
        record = {
            "step": self.step,
            "loss": loss,
            "learning_rate": learning_rate,
        }
        text = json.dumps(record)
        print(text, flush=True)
        if self.config["output"]["save_logs"]:
            with (self.run_dir/"metrics.jsonl").open("a",encoding="utf-8") as f:
                f.write(text +"\n")
                
    def save_checkpoint(self):
        if not self.config["output"]["save_model"]:
            return
        state = {
            "step": self.step,
            "config": self.config,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema":(
                self.ema_model.state_dict()
                if self.ema_model is not None
                else None
            ),
        }
        
        path = self.checkpoint_dir/ f"step_{self.step:09d}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(state, temporary)
        temporary.replace(path)
        
        latest = self.checkpoint_dir/"latest.pt"
        temporary_latest = latest.with_suffix(".pt.tmp")
        shutil.copyfile(path, temporary_latest)
        temporary_latest.replace(latest)
        
        keep = self.config["output"]["keep_last_n_checkpoints"]
        checkpoints = sorted(self.checkpoint_dir.glob("step_*.pt"))
        for old in checkpoints[:-keep]:
            old.unlink()
            
        print(f"Saved:{path}", flush=True)
        
    def load_checkpoint(self, path):
        state = torch.load(
            path, map_location="cpu", weights_only=False
        )
        saved = state["config"]
        for name in ("diffusion", "flow_matching"):
            if saved.get(name) != self.config.get(name):
                raise ValueError("Checkpoint algorithm or schedule differs from the training config")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        
        if self.ema_model is not None:
            self.ema_model.load_state_dict(state["ema"])
            
        print(f"Resumed at step {self.step}", flush=True)
        
    def train(self):
        self.model.train()
        
        try:
            while self.step<self.max_steps:
                learning_rate = self.optimizer.param_groups[0]["lr"]
                loss, updated = self.train_step()
                
                if not updated:
                    print("FP16 overflow: update skipped", flush=True)
                    continue
                
                if self.log_every and self.step % self.log_every == 0:
                    self.log(loss, learning_rate)
                    
                if self.save_every and self.step % self.save_every == 0:
                    self.save_checkpoint()
                    
        except KeyboardInterrupt:
            print("Training interrupted", flush=True)
            
        self.save_checkpoint()