import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import filedialog
from scipy import signal
from scipy.io import wavfile
import matplotlib.pyplot as plt

# --- GLOBAL DEĞİŞKENLER ---
source_audio = None
fs = 44100
current_output = None # Analiz için sentezlenen son veriyi tutar

# --- ANALİZ FONKSİYONU ---
def show_analysis():
    """Sentezlenen sesin zaman ve frekans analizini görselleştirir [cite: 52]"""
    global current_output, fs
    if current_output is None:
        return

    plt.figure(figsize=(10, 8))

    # 1. Zaman Düzlemi Analizi (Dalga Formu) [cite: 82]
    plt.subplot(2, 1, 1)
    time_axis = np.linspace(0, len(current_output) / fs, num=len(current_output))
    plt.plot(time_axis, current_output, color='#4ecdc4')
    plt.title("Sentezlenen Gök Gürültüsü Dalga Formu (Zaman Düzlemi)")
    plt.xlabel("Zaman (saniye)")
    plt.ylabel("Genlik")
    plt.grid(alpha=0.3)

    # 2. Frekans Düzlemi Analizi (Spektrogram) [cite: 53, 87]
    plt.subplot(2, 1, 2)
    plt.specgram(current_output, Fs=fs, cmap='magma')
    plt.title("Spektral Analiz (Frekans Düzlemi)")
    plt.xlabel("Zaman (saniye)")
    plt.ylabel("Frekans (Hz)")
    plt.ylim(0, 5000) # Gök gürültüsü alçak frekans odaklıdır [cite: 90]
    
    plt.tight_layout()
    plt.show()

# --- SENTEZ MOTORU ---
def update_sound(event=None):
    global source_audio, fs, current_output
    if source_audio is None:
        return

    # Sürgülerden parametrelerin alınması [cite: 28, 67]
    p_factor = float(pitch_slider.get())
    g_size = float(size_slider.get())
    g_density = int(dens_slider.get())

    output_duration = 5.0
    output = np.zeros(int(fs * output_duration))
    grain_size_samples = int(g_size * fs)

    # Granülasyon ve Asenkron Sentez Döngüsü [cite: 24, 62]
    for i in range(g_density):
        # Kaynak sesten rastgele tanecik seçimi [cite: 61]
        start = np.random.randint(0, len(source_audio) - grain_size_samples)
        grain = source_audio[start:start + grain_size_samples]

        # Perde Kaydırma (Resampling) [cite: 62, 69]
        new_size = int(len(grain) / p_factor)
        grain_pitched = signal.resample(grain, new_size)
        
        # Hanning Penceresi uygulaması [cite: 48, 74]
        window = np.hanning(len(grain_pitched))
        grain_pitched = grain_pitched * window

        # Stokastik zamanlama ve üstel sönümlenme [cite: 76, 78]
        current_progress = i / g_density
        delay = np.random.exponential(scale=1.5) * fs 
        out_start = int(0.2 * fs + delay)
        
        if out_start + len(grain_pitched) < len(output):
            # Gök gürültüsü sönümlenme algoritması [cite: 79, 86]
            fade_out = np.exp(-current_progress * 2.5) 
            output[out_start:out_start + len(grain_pitched)] += grain_pitched * fade_out * 0.7

    # Genlik Normalizasyonu [cite: 80]
    if np.max(np.abs(output)) > 0:
        output = output / np.max(np.abs(output))
    
    current_output = output # Analiz fonksiyonu için sakla
    sd.play(output, fs)

# --- DOSYA YÖNETİMİ ---
def load_file():
    global source_audio, fs
    file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
    if file_path:
        samplerate, data = wavfile.read(file_path)
        if len(data.shape) > 1: data = data[:, 0] # Stereo -> Mono [cite: 60]
        source_audio = data.astype(float) / np.max(np.abs(data))
        status_label.config(text=f"Yüklendi: {file_path.split('/')[-1]}", fg="#4ecdc4")
        update_sound()

# --- GRAFİK KULLANICI ARAYÜZÜ (GUI) ---
root = tk.Tk()
root.title("Real-Time Thunder Lab")
root.geometry("400x600")
root.configure(bg="#0a0a0a")

tk.Label(root, text="THUNDER DESIGNER", fg="#4ecdc4", bg="#0a0a0a", font=("Helvetica", 16, "bold")).pack(pady=15)
status_label = tk.Label(root, text="Lütfen bir .wav dosyası seçin", fg="gray", bg="#0a0a0a")
status_label.pack()

btn_load = tk.Button(root, text="1. DOSYA SEÇ", command=load_file, bg="#4ecdc4", fg="#0a0a0a", font=("Helvetica", 10, "bold"), width=25)
btn_load.pack(pady=10)

# Analiz Butonu (Yeni Eklendi)
btn_analyze = tk.Button(root, text="ANALİZİ GÖSTER (GRAFİK)", command=show_analysis, bg="#ffc107", fg="#0a0a0a", font=("Helvetica", 10, "bold"), width=25)
btn_analyze.pack(pady=5)

tk.Label(root, text="2. PARAMETRELERİ DEĞİŞTİR", fg="white", bg="#0a0a0a", font=("Helvetica", 10, "italic")).pack(pady=10)

# Sürgüler [cite: 67]
tk.Label(root, text="Pitch (Kalınlık)", fg="white", bg="#0a0a0a").pack()
pitch_slider = tk.Scale(root, from_=0.05, to=0.5, resolution=0.01, orient="horizontal", bg="#0a0a0a", fg="#4ecdc4", length=300)
pitch_slider.set(0.12)
pitch_slider.bind("<ButtonRelease-1>", update_sound)
pitch_slider.pack(pady=5)

tk.Label(root, text="Grain Size (Tane Boyutu)", fg="white", bg="#0a0a0a").pack()
size_slider = tk.Scale(root, from_=0.1, to=0.5, resolution=0.01, orient="horizontal", bg="#0a0a0a", fg="#4ecdc4", length=300)
size_slider.set(0.35)
size_slider.bind("<ButtonRelease-1>", update_sound)
size_slider.pack(pady=5)

tk.Label(root, text="Density (Yoğunluk)", fg="white", bg="#0a0a0a").pack()
dens_slider = tk.Scale(root, from_=50, to=400, orient="horizontal", bg="#0a0a0a", fg="#4ecdc4", length=300)
dens_slider.set(200)
dens_slider.bind("<ButtonRelease-1>", update_sound)
dens_slider.pack(pady=5)

footer = tk.Label(root, text="Istanbul Ticaret University | Sayısal Ses Projesi", fg="#444444", bg="#0a0a0a", font=("Helvetica", 7))
footer.pack(side="bottom", pady=20)

root.mainloop()