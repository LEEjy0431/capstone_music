from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH
import pretty_midi
import librosa
import soundfile as sf
import numpy as np
import os
import tempfile

def extract_notes_from_audio(audio_path):
    """
    Basic Pitch(AMT 딥러닝 모델)로 WAV에서 음표 추출.
    pitch, onset, duration feature 포함.
    (AMT 연구 기반: Pati et al., 2018)
    """
    played_notes = []
    try:
        y, sr = sf.read(audio_path)
        if y.ndim == 2:
            y = np.mean(y, axis=1)
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_wav_path = tmp.name
        sf.write(tmp_wav_path, y, 44100)

        onnx_model_path = os.path.join(
            os.path.dirname(ICASSP_2022_MODEL_PATH), "nmp.onnx"
        )

        with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as tmp:
            tmp_mid_path = tmp.name

        model_output, midi_data, note_events = predict(
            tmp_wav_path,
            onnx_model_path,
            onset_threshold=0.7,
            frame_threshold=0.4,
            minimum_note_length=120,
            minimum_frequency=60,
            maximum_frequency=2000,
        )
        midi_data.write(tmp_mid_path)
        os.unlink(tmp_wav_path)

        midi = pretty_midi.PrettyMIDI(tmp_mid_path)
        os.unlink(tmp_mid_path)

        if not midi.instruments:
            return []

        instrument = midi.instruments[0]
        for note in instrument.notes:
            note_name = librosa.midi_to_note(note.pitch)
            duration = round(note.end - note.start, 3)
            if duration >= 0.05:
                played_notes.append({
                    'note': note_name,
                    'pitch': note.pitch,
                    'start': round(note.start, 2),
                    'end': round(note.end, 2),
                    'duration': duration,
                    'velocity': note.velocity
                })

        played_notes.sort(key=lambda x: x['start'])
        return played_notes

    except Exception as e:
        print(f"[Module 2 Error] 화음 인식 중 문제 발생: {e}")
        return played_notes

def extract_onset_sequence(audio_path):
    """
    DTW 정렬을 위한 onset 시퀀스 추출.
    (Score Following 기반: Ewert, n.d.)
    """
    notes = extract_notes_from_audio(audio_path)
    if not notes:
        return np.array([]), np.array([])
    onsets = np.array([n['start'] for n in notes])
    pitches = np.array([n['pitch'] for n in notes])
    return onsets, pitches