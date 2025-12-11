"""
Enhanced inference script with batch processing, better sampling, and optimizations.
"""
from PIL import Image
import torch
import fire
from typing import List, Optional, Union
import logging
from pathlib import Path

from processing_paligemma import PaliGemmaProcessor
from modeling_gemma import KVCache, PaliGemmaForConditionalGeneration
from utils import load_hf_model
from utils_optimization import optimize_model_for_inference, count_parameters

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedInference:
    """Enhanced inference class with batch processing and optimizations"""
    
    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        use_quantization: bool = False,
        quantization_bits: int = 8,
        use_torch_compile: bool = False,
        only_cpu: bool = False,
    ):
        """
        Initialize enhanced inference.
        
        Args:
            model_path: Path to model directory
            device: Device to use (auto-detected if None)
            use_quantization: Whether to use quantization
            quantization_bits: Bits for quantization (8 or 4)
            use_torch_compile: Whether to compile model
            only_cpu: Force CPU usage
        """
        # Setup device
        if device is None:
            if only_cpu:
                device = "cpu"
            elif torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        logger.info(f"Using device: {device}")
        
        # Load model
        logger.info("Loading model...")
        model, tokenizer = load_hf_model(model_path, device)
        
        # Optimize model
        if use_quantization or use_torch_compile:
            logger.info("Optimizing model for inference...")
            model = optimize_model_for_inference(
                model,
                use_quantization=use_quantization,
                quantization_bits=quantization_bits,
                use_torch_compile=use_torch_compile,
            )
        else:
            model = model.to(device).eval()
        
        self.model = model
        
        # Setup processor
        num_image_tokens = model.config.vision_config.num_image_tokens
        image_size = model.config.vision_config.image_size
        self.processor = PaliGemmaProcessor(tokenizer, num_image_tokens, image_size)
        
        # Print model info
        param_counts = count_parameters(model)
        logger.info(f"Model loaded: {param_counts['total_millions']:.2f}M parameters")
    
    def generate(
        self,
        image_path: Union[str, Image.Image],
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        repetition_penalty: float = 1.1,
        stop_tokens: Optional[List[str]] = None,
    ) -> str:
        """
        Generate text from image and prompt.
        
        Args:
            image_path: Path to image or PIL Image
            prompt: Text prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling
            do_sample: Whether to use sampling
            repetition_penalty: Repetition penalty
            stop_tokens: Additional stop tokens
        
        Returns:
            Generated text
        """
        # Load image
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path
        
        # Process inputs
        model_inputs = self.processor(text=[prompt], images=[image])
        model_inputs = {k: v.to(self.device) for k, v in model_inputs.items()}
        
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        pixel_values = model_inputs["pixel_values"]
        
        kv_cache = KVCache()
        stop_token = self.processor.tokenizer.eos_token_id
        stop_token_ids = [stop_token]
        
        if stop_tokens:
            for token in stop_tokens:
                token_id = self.processor.tokenizer.convert_tokens_to_ids(token)
                if token_id != self.processor.tokenizer.unk_token_id:
                    stop_token_ids.append(token_id)
        
        generated_tokens = []
        generated_text = ""
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                outputs = self.model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    attention_mask=attention_mask,
                    kv_cache=kv_cache,
                )
                kv_cache = outputs["kv_cache"]
                next_token_logits = outputs["logits"][:, -1, :]
                
                # Apply repetition penalty
                if repetition_penalty != 1.0 and len(generated_tokens) > 0:
                    for token_id in set(generated_tokens):
                        if next_token_logits[0, token_id] < 0:
                            next_token_logits[0, token_id] *= repetition_penalty
                        else:
                            next_token_logits[0, token_id] /= repetition_penalty
                
                # Sample next token
                if do_sample:
                    # Apply temperature
                    next_token_logits = next_token_logits / temperature
                    
                    # Top-k filtering
                    if top_k > 0:
                        indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                        next_token_logits[indices_to_remove] = float('-inf')
                    
                    # Top-p sampling
                    probs = torch.softmax(next_token_logits, dim=-1)
                    next_token = self._sample_top_p(probs, top_p)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                next_token = next_token.squeeze(0)
                generated_tokens.append(next_token.item())
                
                # Check stop conditions
                if next_token.item() in stop_token_ids:
                    break
                
                # Decode to check for stop strings
                generated_text = self.processor.tokenizer.decode(
                    torch.tensor(generated_tokens), skip_special_tokens=True
                )
                if stop_tokens:
                    for stop_str in stop_tokens:
                        if stop_str in generated_text:
                            return generated_text
                
                # Update inputs for next iteration
                input_ids = next_token.unsqueeze(-1)
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((1, 1), device=self.device)], dim=-1
                )
        
        # Final decode
        generated_text = self.processor.tokenizer.decode(
            torch.tensor(generated_tokens), skip_special_tokens=True
        )
        return generated_text
    
    def generate_batch(
        self,
        image_paths: List[Union[str, Image.Image]],
        prompts: List[str],
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> List[str]:
        """
        Generate text for a batch of images and prompts.
        
        Args:
            image_paths: List of image paths or PIL Images
            prompts: List of prompts
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            do_sample: Whether to use sampling
        
        Returns:
            List of generated texts
        """
        results = []
        for image_path, prompt in zip(image_paths, prompts):
            result = self.generate(
                image_path,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
            )
            results.append(result)
        return results
    
    @staticmethod
    def _sample_top_p(probs: torch.Tensor, p: float) -> torch.Tensor:
        """Top-p (nucleus) sampling"""
        probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
        probs_sum = torch.cumsum(probs_sort, dim=-1)
        mask = probs_sum - probs_sort > p
        probs_sort[mask] = 0.0
        probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
        next_token = torch.multinomial(probs_sort, num_samples=1)
        next_token = torch.gather(probs_idx, -1, next_token)
        return next_token


def main(
    model_path: str,
    prompt: str,
    image_file_path: str,
    max_tokens_to_generate: int = 100,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 50,
    do_sample: bool = True,
    repetition_penalty: float = 1.1,
    use_quantization: bool = False,
    quantization_bits: int = 8,
    use_torch_compile: bool = False,
    only_cpu: bool = False,
):
    """Main inference function"""
    # Initialize inference
    inferencer = EnhancedInference(
        model_path,
        use_quantization=use_quantization,
        quantization_bits=quantization_bits,
        use_torch_compile=use_torch_compile,
        only_cpu=only_cpu,
    )
    
    # Generate
    logger.info("Running inference...")
    generated_text = inferencer.generate(
        image_file_path,
        prompt,
        max_new_tokens=max_tokens_to_generate,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty,
    )
    
    print(f"Prompt: {prompt}")
    print(f"Generated: {generated_text}")
    print(f"Full output: {prompt}{generated_text}")


if __name__ == "__main__":
    fire.Fire(main)





