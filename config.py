"""
Configuration management for SIGMA-VL project.
SIGMA-VL: SigLIP + Gemma Vision-Language Architecture
Supports both training and inference configurations.
"""
from dataclasses import dataclass, field
from typing import Optional, List
import json
import os


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    model_path: str
    image_size: int = 224
    max_seq_length: int = 2048
    use_flash_attention: bool = True
    use_quantization: bool = False
    quantization_bits: int = 8
    use_torch_compile: bool = False


@dataclass
class TrainingConfig:
    """Training configuration"""
    output_dir: str = "./checkpoints"
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    save_steps: int = 500
    eval_steps: int = 250
    logging_steps: int = 10
    save_total_limit: int = 3
    use_qlora: bool = True
    qlora_r: int = 64
    qlora_alpha: int = 16
    qlora_dropout: float = 0.05
    use_fp16: bool = True
    use_bf16: bool = False
    dataloader_num_workers: int = 4
    seed: int = 42


@dataclass
class InferenceConfig:
    """Inference configuration"""
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True
    repetition_penalty: float = 1.1
    length_penalty: float = 1.0
    num_beams: int = 1
    early_stopping: bool = True
    use_kv_cache: bool = True


@dataclass
class DataConfig:
    """Data loading configuration"""
    train_data_path: str
    val_data_path: Optional[str] = None
    test_data_path: Optional[str] = None
    image_column: str = "image"
    text_column: str = "text"
    prompt_template: str = "{text}"
    max_samples: Optional[int] = None
    image_augmentation: bool = True


@dataclass
class ExperimentConfig:
    """Experiment tracking configuration"""
    use_wandb: bool = True
    wandb_project: str = "sigma-vl"
    wandb_entity: Optional[str] = None
    experiment_name: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    resume_from_checkpoint: Optional[str] = None


@dataclass
class OptimizerConfig:
    """Optimizer configuration"""
    optimizer_type: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1


@dataclass
class Config:
    """Main configuration class"""
    model: ModelConfig
    training: TrainingConfig
    inference: InferenceConfig
    data: DataConfig
    experiment: ExperimentConfig
    optimizer: OptimizerConfig

    @classmethod
    def from_json(cls, json_path: str) -> "Config":
        """Load configuration from JSON file"""
        with open(json_path, "r") as f:
            config_dict = json.load(f)
        
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            training=TrainingConfig(**config_dict.get("training", {})),
            inference=InferenceConfig(**config_dict.get("inference", {})),
            data=DataConfig(**config_dict.get("data", {})),
            experiment=ExperimentConfig(**config_dict.get("experiment", {})),
            optimizer=OptimizerConfig(**config_dict.get("optimizer", {})),
        )

    def to_json(self, json_path: str):
        """Save configuration to JSON file"""
        config_dict = {
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "inference": self.inference.__dict__,
            "data": self.data.__dict__,
            "experiment": self.experiment.__dict__,
            "optimizer": self.optimizer.__dict__,
        }
        with open(json_path, "w") as f:
            json.dump(config_dict, f, indent=2)





