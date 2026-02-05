from utils.functions import preprocess_audio, get_transcription, calc_wer

import numpy as np
import warnings
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", message=".*generation_config.*")
warnings.filterwarnings("ignore", message=".*attention mask is not set.*")
warnings.filterwarnings("ignore", message=".*custom logits processor.*")

import os

path_models = "./models/"
path_data = "./data/"

def main():

    #scores = {} # dict to collect scores
    all_audio_lst, true_transcription_lst = [], []
    
    for filename in os.listdir(path_data):
        if filename.endswith('.mp3'):               # Выбираем аудиофайлы
            file_path = os.path.join(path_data, filename)
            all_audio_lst.append(file_path)
            true_transcription_lst.append(file_path[:-4]+'_true.txt')
    
    wer_scores = dict()                             # словарь для записи метрик

    for audio_path, transcription_path in zip(all_audio_lst, true_transcription_lst):
        
        wav, sr = preprocess_audio(audio_path)
        
        transcription = get_transcription(
            wav=wav, 
            sr=sr,
            model_path=path_models + "whisper-base-ru-pruned"
        )
                
        # transcription
        with open(transcription_path, encoding='utf-8') as f:
            true = (
                f.read()
                .replace('\n','')
                .replace("Оператор", "")
                .replace("Абонент", "")
                .strip()
            )
        wer_scores[audio_path[8:-4]] = round(
            calc_wer(true, transcription), 5
        )
        
    print(wer_scores.values()) # смотрим качество для всех файлов
    print(f'Mean score: {np.array(list(wer_scores.values())).mean():.5}') # среднее
                

if __name__ == "__main__":
    main()
