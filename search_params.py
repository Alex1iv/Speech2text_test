from utils.functions import preprocess_audio, get_transcription, calc_wer

import numpy as np
import warnings
warnings.filterwarnings("ignore")
warnings.filterwarnings(
    "ignore",
    message=".*generation_config.*"
)

warnings.filterwarnings(
    "ignore",
    message=".*attention mask is not set.*"
)

warnings.filterwarnings(
    "ignore",
    message=".*custom logits processor.*"
)

import os
import sys
#sys.path.insert(1, '../')
#from utils.reader_config import config_reader
#config = config_reader('./config/config.json') 

path_models = "./models/"
path_data = "./data/"
from tqdm import tqdm
#import hydra

#@hydra.main(version_base=None, config_path="configs", config_name="defaults")
def main():
    #hop_length = np.arange(75, 300, 25)
    #frame_lengths=np.arange(1750, 2300, 50)
    silance_paddings = np.linspace(0.05, 0.25, 9)
    scores = {} # dict to collect scores
    #global_scores = {}
    with tqdm(total=len(silance_paddings), desc="Evaluating top_db thresholds") as pbar:
        for silance_padding in silance_paddings:
            #scores = {} # dict to collect scores
            #for hop in hop_length:
            all_audio_lst, true_transcription_lst = [], []
            
            for filename in os.listdir(path_data):
                if filename.endswith('.mp3'):               # Выбираем аудиофайлы
                    file_path = os.path.join(path_data, filename)
                    all_audio_lst.append(file_path)
                    true_transcription_lst.append(file_path[:-4]+'_true.txt')
            
            wer_scores = dict()                             # словарь для записи метрик

            for audio_path, transcription_path in zip(all_audio_lst, true_transcription_lst):
                wav, sr = preprocess_audio(
                    audio_path,
                    silance_padding_val=silance_padding, 
                    top_db=20,          # The threshold (in decibels) below reference to consider as silence
                    frame_length=2048,  # samples per analysis frame
                    hop_length=225
                    )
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
                
            #print(wer_scores.values()) # смотрим качество для всех файлов
            #print(f'Mean score: {np.array(list(wer_scores.values())).mean():.5}') # среднее
            
            scores[silance_padding] = round(
                np.mean(list(wer_scores.values())), 5
            )
            
            pbar.update(1)
            #scores[frame_length] = scores
    pbar.close()

    print(scores)

if __name__ == "__main__":
    main()