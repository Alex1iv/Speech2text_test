import editdistance
import numpy as np
import librosa

import torch

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from transformers import WhisperForConditionalGeneration, WhisperProcessor


def preprocess_audio(audio_path:str,
    silance_padding_val:float=0.1,
    top_db:int=20,          # The threshold (in decibels) below reference to consider as silence
    frame_length:int=2048,  # samples per analysis frame
    hop_length:int=225,      # samples between analysis frames
    target_sr:int=16000,
    verbose:bool=False,
    )->tuple:
    """
    Preprocess stereo audio file to match Whisper's requirements:
    - loading two channels
    - resampling
    - loudness normalization per channel
    - silence-aware segmentation
    Args:
        audio_path (str): path to audio directory
        target_sr (int, optional): Sampling rate. Defaults to 16000.

    Returns:
        (tuple): loaded audiofile and its sampling rate
    """    
    if verbose:
        print(f"Loading and preprocessing audio: {audio_path}")

    # Load audio file, and keep stereo
    wav, sr = librosa.load(audio_path, sr=target_sr)#, mono=False

    if wav.ndim == 1:
        # Fallback: mono file
        wav = np.expand_dims(wav, axis=0)
    
    if verbose:    
        print(f"Detected {wav.shape[0]} channel(s)") 
    #print(f"Original duration: {len(wav)/sr:.2f} seconds")
    
    processed_channels = [] # list to store channels separately
    
    for ch_idx in range(wav.shape[0]):
        channel = wav[ch_idx]
        
        # Normalize loudness per speaker (RMS-based)
        rms = np.sqrt(np.mean(channel**2))
        
        if rms > 0:
            channel = channel / rms * 0.1  # target RMS ≈ -20 dB

        # Remove long silence (keeps speech)
        intervals = librosa.effects.split(
            channel,
            # phone calls often need lower threshold
            top_db=top_db,              # The threshold (in decibels) below reference to consider as silence
            frame_length=frame_length,  #  samples per analysis frame
            hop_length=hop_length       #  samples between analysis frames
        )

        #print(f"Detected {len(intervals)} speech segments")

        # Concatenate speech segments with short pauses preserved
        chunks = []
        silence_padding = int(silance_padding_val * sr)  # 150 ms pause between segments

        for start, end in intervals:
            chunks.append(channel[start:end])
            chunks.append(np.zeros(silence_padding))
        
        if chunks:
            channel = np.concatenate(chunks)
            
        processed_channels.append(channel)
        
        if verbose:
            print(
                f"Channel {ch_idx}: "
                f"{len(channel)/sr:.2f} sec after preprocessing"
            )

    # print(f"Processed duration: {len(wav)/sr:.2f} seconds")
    return processed_channels, sr

def calc_wer(target_text: str, pred_text: str):
    assert len(target_text) != 0
    return editdistance.eval(target_text.split(), pred_text.split())/ len(target_text.split())   
    #raise NotImplementedError
    

def calc_cer(target_text: str, pred_text: str):
    return editdistance.eval(target_text, pred_text)/ len(target_text)


def import_whisper(local_path:str):
    processor = WhisperProcessor.from_pretrained(local_path, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(local_path, local_files_only=True)
    #tokenizer= WhisperTokenizer.from_pretrained(local_path)

    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.return_timestamps = False
    model.generation_config._from_model_config = True
    model.config.suppress_tokens = []
    model.generation_config.suppress_tokens = []
    model.generation_config.begin_suppress_tokens = [200, 4197]
    model.generation_config.pad_token_id = model.generation_config.eos_token_id
    
    # Generate token ids with forced Russian decoder prompt
    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="russian", 
        task="transcribe")
    
    return model, processor, forced_decoder_ids


def get_transcription(
    wav:np.array, 
    sr:int, 
    model_path:str
    )->str:
    """Transcribe audio to text

    Args:
        wav (np.array): sound in the .wav format
        sr (int): sound rate
        model_path (str, optional): model path. Defaults to path_models+"whisper-base-ru-pruned".

    Returns:
        str: audio transcription
    """    
    model, processor, forced_decoder_ids = import_whisper(model_path)
    # Chunk parameters
    chunk_length_s = 30
    chunk_samples = chunk_length_s * sr
    
    
    all_transcriptions = []
    
    for speaker_id, channel_wav in enumerate(wav):
        transcriptions = []

        for i in range(0, len(channel_wav), chunk_samples):
            chunk = channel_wav[i:i + chunk_samples]

            if len(chunk) < sr:  # skip chunks shorter than 1 sec
                continue

            input_features = processor(
                chunk,
                sampling_rate=sr,
                return_tensors="pt"
            ).input_features

            with torch.no_grad():
                predicted_ids = model.generate(
                    input_features,
                    forced_decoder_ids=forced_decoder_ids,
                    max_new_tokens=440,
                    no_repeat_ngram_size=3
                )

            text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

            if text.strip():
                transcriptions.append(text.strip())
        
        speaker_text = " ".join(transcriptions)
        
        all_transcriptions.append(
            f"[SPEAKER {speaker_id + 1}] {speaker_text}"
        )
        
              
    transcription = "\n".join(all_transcriptions)#" ".join(transcriptions)
    transcription = transcription.replace('�', '').strip()
    return transcription