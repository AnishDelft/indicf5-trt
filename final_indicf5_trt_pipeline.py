#!/usr/bin/env python3
"""
IndicF5 TTS with TensorRT-Optimized Vocoder
Complete end-to-end pipeline for high-performance text-to-speech
"""

import sys
import os
import time
import torch
import soundfile as sf
import importlib.util

# Add paths
sys.path.insert(0, '/workspace/IndicF5')
sys.path.insert(0, '/workspace/F5-TTS/src')

from f5_tts.model import DiT
from f5_tts.infer.utils_infer import load_model, load_vocoder, infer_process

# Import TRTVocoder
spec = importlib.util.spec_from_file_location('trt_vocoder_module', '3_trt_vocoder.py')
trt_vocoder_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trt_vocoder_module)
TRTVocoder = trt_vocoder_module.TRTVocoder


def load_model_fixed(model_cls, model_cfg, ckpt_path, mel_spec_type='vocos', vocab_file='', device='cuda'):
    """Load model with fix for torch.compile() saved checkpoints"""
    from f5_tts.model import CFM
    from f5_tts.model.utils import get_tokenizer
    
    # Get tokenizer
    vocab_char_map, vocab_size = get_tokenizer(vocab_file, 'custom')
    
    # Create model
    model = CFM(
        transformer=model_cls(**model_cfg, text_num_embeds=vocab_size, mel_dim=100),
        mel_spec_kwargs=dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, 
                            target_sample_rate=24000, mel_spec_type=mel_spec_type),
        vocab_char_map=vocab_char_map,
    ).to(device)
    
    # Load checkpoint
    print(f'Loading checkpoint from: {ckpt_path}')
    # Load checkpoint - handle both .pt and .safetensors
    if ckpt_path.endswith('.safetensors'):
        from safetensors.torch import load_file
        state_dict = load_file(ckpt_path, device=str(device))
        checkpoint = {'model_state_dict': state_dict}
    else:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    # Handle torch.compile() saved models - strip _orig_mod prefix
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Strip _orig_mod. prefix if present
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('_orig_mod.', '')
        new_state_dict[new_key] = v
    
    # Load with strict=False to handle any remaining mismatches
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    
    return model


class TRTVocoderWrapper:
    """Wrapper to make TRTVocoder compatible with F5-TTS interface"""
    def __init__(self, trt_vocoder):
        self.trt_vocoder = trt_vocoder
        
    def decode(self, mel):
        """Decode mel spectrogram to audio"""
        if isinstance(mel, torch.Tensor):
            mel_np = mel.cpu().numpy()
        else:
            mel_np = mel
        audio_np = self.trt_vocoder.infer(mel_np)
        return torch.from_numpy(audio_np)
    
    def to(self, device):
        return self


class IndicF5Pipeline:
    """Complete IndicF5 TTS pipeline with TensorRT vocoder"""
    
    def __init__(self, model_ckpt, vocab_path, trt_engine_path, use_trt=True, device='cuda'):
        print('='*70)
        print('IndicF5 TTS Pipeline with TensorRT Optimization')
        print('='*70)
        
        self.device = device
        
        print('\nStep 1: Loading IndicF5 DiT model...')
        self.model = load_model_fixed(
            DiT,
            dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
            model_ckpt,
            mel_spec_type='vocos',
            vocab_file=vocab_path,
            device=device
        )
        print('✓ DiT model loaded')
        
        self.use_trt = use_trt and os.path.exists(trt_engine_path)
        
        if self.use_trt:
            print('\nStep 2: Loading TensorRT vocoder...')
            trt_vocoder = TRTVocoder(trt_engine_path)
            self.vocoder = TRTVocoderWrapper(trt_vocoder)
            print('✓ TensorRT vocoder loaded')
        else:
            print('\nStep 2: Loading PyTorch vocoder...')
            self.vocoder = load_vocoder(vocoder_name='vocos', is_local=False, device=device)
            print('✓ PyTorch vocoder loaded')
        
        print('\n' + '='*70)
        print('✓ Pipeline Ready!')
        vocoder_type = 'TensorRT' if self.use_trt else 'PyTorch'
        print(f'  Using: {vocoder_type} vocoder')
        print('='*70)
    
    def generate(self, text, ref_audio_path, ref_text='', output_path='final.wav',
                 steps=32, cfg_strength=2.0, speed=1.0, cross_fade_duration=0.15):
        """Generate speech from text"""
        print('\n' + '='*70)
        print('Generating Audio')
        print('='*70)
        print(f'Text: {text}')
        print(f'Reference: {ref_audio_path}')
        
        total_start = time.time()
        
        print('\nProcessing...')
        audio, final_sample_rate, _ = infer_process(
            ref_audio_path,
            ref_text,
            text,
            self.model,
            self.vocoder,
            mel_spec_type='vocos',
            nfe_step=steps,
            cfg_strength=cfg_strength,
            speed=speed,
            cross_fade_duration=cross_fade_duration,
            device=self.device,
        )
        
        total_time = time.time() - total_start
        
        sf.write(output_path, audio, final_sample_rate)
        
        duration = len(audio) / final_sample_rate
        rtf = total_time / duration
        
        print('\n' + '='*70)
        print('✓ Generation Complete!')
        print('='*70)
        print(f'Audio duration: {duration:.2f}s')
        print(f'Generation time: {total_time:.2f}s')
        print(f'Real-Time Factor: {rtf:.4f}')
        vocoder_type = 'TensorRT' if self.use_trt else 'PyTorch'
        print(f'Vocoder: {vocoder_type}')
        print(f'Saved to: {output_path}')
        print('='*70)
        
        return audio, final_sample_rate, {
            'duration': duration,
            'generation_time': total_time,
            'rtf': rtf,
            'vocoder': 'TensorRT' if self.use_trt else 'PyTorch'
        }


def main():
    """Demo of the complete pipeline"""
    
    pipeline = IndicF5Pipeline(
        model_ckpt='/workspace/IndicF5/model.safetensors',
        vocab_path='/workspace/IndicF5/checkpoints/vocab.txt',
        trt_engine_path='/workspace/IndicF5/trt_pipeline/vocoder_indicf5.trt',
        use_trt=True,
        device='cuda'
    )
    
    ref_audio = '/workspace/IndicF5/prompts/PAN_F_HAPPY_00001.wav'
    ref_text = 'ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।'
    gen_text = 'नमस्ते! संगीत की तरह जीवन भी खूबसूरत होता है, बस इसे सही ताल में जीना आना चाहिए.'
    
    print('\nGenerating speech with IndicF5 + TensorRT...')
    audio, sr, stats = pipeline.generate(
        text=gen_text,
        ref_audio_path=ref_audio,
        ref_text=ref_text,
        output_path='final.wav',
        steps=32,
        cfg_strength=2.0,
        speed=1.0
    )
    
    print('\nGeneration Statistics:')
    for key, value in stats.items():
        print(f'  {key}: {value}')
    
    print('\n' + '='*70)
    print('✓ Complete! Audio saved to: final.wav')
    print('='*70)


if __name__ == '__main__':
    main()
