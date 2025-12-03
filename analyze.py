# analyzer.py
import io
import base64

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # usa backend sem janela gráfica
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks, detrend, savgol_filter


# --------------------------------------------------------
# PARSE ROBUSTO DO TIMESTAMP
# --------------------------------------------------------
def parse_timestamp_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Garante que exista uma coluna 'Timestamp' em formato datetime,
    aceitando variações de nome e de formato.
    """

    # tenta achar coluna equivalente a "Timestamp" (case-insensitive)
    if "Timestamp" not in df.columns:
        possiveis = [c for c in df.columns if c.strip().lower() == "timestamp"]
        if possiveis:
            df = df.rename(columns={possiveis[0]: "Timestamp"})
        else:
            raise ValueError(
                "O arquivo CSV deve conter uma coluna chamada 'Timestamp' "
                "(por exemplo: Timestamp, timestamp, TIMESTAMP)."
            )

    # tentativa direta
    ts = pd.to_datetime(
        df["Timestamp"],
        errors="coerce",
        dayfirst=True,
        infer_datetime_format=True,
    )

    # se mais de 50% deu NaT, tenta limpar strings e converter de novo
    if ts.isna().mean() > 0.5:
        ts_str = (
            df["Timestamp"]
            .astype(str)
            .str.replace(r"[^0-9:/\-\s\.T]", "", regex=True)
            .str.strip()
        )
        ts = pd.to_datetime(
            ts_str,
            errors="coerce",
            dayfirst=True,
            infer_datetime_format=True,
        )

    if ts.isna().all():
        raise ValueError(
            "A coluna 'Timestamp' contém valores inválidos ou em formato incorreto. "
            "Use algo como '14:17:20', '14/12/2025 17:30:22' ou '2025-12-14T17:30:22'."
        )

    df = df.copy()
    df["Timestamp"] = ts
    df = df.dropna(subset=["Timestamp"])

    if df.empty:
        raise ValueError(
            "Depois de converter o 'Timestamp', nenhuma linha válida restou. "
            "Verifique se a coluna possui horários válidos."
        )

    return df


# --------------------------------------------------------
# FUNÇÃO PRINCIPAL
# --------------------------------------------------------
def read_csv_safely(file):
    """
    Tenta ler o CSV com diferentes codificações,
    permitindo arquivos do Excel que não estão em UTF-8.
    """
    encodings_to_try = ["utf-8", "latin-1", "windows-1252"]

    last_error = None
    for enc in encodings_to_try:
        try:
            return pd.read_csv(file, encoding=enc)
        except Exception as e:
            last_error = e

    raise ValueError(f"Erro ao ler CSV com diferentes codificações: {last_error}")


def analyze_csv(file_storage):
    """
    Função de análise principal com leitura robusta de CSV.
    """

    # ========================
    # 1. Leitura segura do CSV
    # ========================
    try:
        df = read_csv_safely(file_storage)
    except Exception as e:
        raise ValueError(f"Erro ao ler o CSV: {e}")

    # TENTA PARSEAR TIMESTAMP AUTOMÁTICO
    if "Timestamp" in df.columns:
        try:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        except:
            raise ValueError("A coluna Timestamp não pôde ser convertida.")

        if df["Timestamp"].isna().all():
            raise ValueError("A coluna Timestamp contém valores inválidos ou formato incorreto.")

        df = df.dropna(subset=["Timestamp"])

    # -------------------------
    # RESTO DO SEU CÓDIGO AQUI
    # -------------------------

    # 2) Timestamp robusto
    df = parse_timestamp_column(df)
    df = df.sort_values("Timestamp").reset_index(drop=True)

    cols = df.columns

    # Detecta qual esquema de colunas está presente
    has_old = all(c in cols for c in ["Peso (kg)", "Dorsiflexao"])
    has_new = all(
        c in cols
        for c in ["Forca_extensao_joelho_Nm_kg", "Angulo_pe_graus"]
    )
    has_flex = all(
        c in cols
        for c in ["Forca_flexao_perna", "Angulo_joelho_graus"]
    )

    if not (has_old or has_new or has_flex):
        raise ValueError(
            "CSV inválido. Use um dos formatos:\n"
            "1) 'Timestamp', 'Peso (kg)', 'Dorsiflexao'\n"
            "2) 'Timestamp', 'Forca_extensao_joelho_Nm_kg', 'Angulo_pe_graus'\n"
            "3) 'Timestamp', 'Forca_flexao_perna', 'Angulo_joelho_graus'"
        )

    # 3) Frequência de amostragem
    dt = df["Timestamp"].diff().dt.total_seconds().mean()
    if dt is None or np.isnan(dt) or dt <= 0:
        raise ValueError("Não foi possível estimar dt a partir da coluna 'Timestamp'.")
    fs = 1.0 / dt  # Hz

    # 4) Seleção dos sinais
    if has_old:
        force = df["Peso (kg)"].values
        ankle = df["Dorsiflexao"].values
        label_force = "Força filtrada (Peso)"
        label_ankle = "Dorsiflexão filtrada"
        label_fft_force = "FFT Força"
        label_fft_ankle = "FFT Dorsiflexão"
    elif has_new:
        force = df["Forca_extensao_joelho_Nm_kg"].values
        ankle = df["Angulo_pe_graus"].values
        label_force = "Força ext. joelho (filtrada)"
        label_ankle = "Ângulo do pé (filtrado)"
        label_fft_force = "FFT Força ext. joelho"
        label_fft_ankle = "FFT Ângulo do pé"
    else:  # has_flex
        force = df["Forca_flexao_perna"].values
        ankle = df["Angulo_joelho_graus"].values
        label_force = "Força flex. perna (filtrada)"
        label_ankle = "Ângulo joelho (filtrado)"
        label_fft_force = "FFT Força flex. perna"
        label_fft_ankle = "FFT Ângulo joelho"

    if len(force) < 10:
        raise ValueError("Sinal muito curto para análise (menos de 10 amostras).")

    # 5) Pré-processamento
    force_detrended = detrend(force)
    ankle_detrended = detrend(ankle)

    n = len(force_detrended)
    window_length = 21
    if window_length >= n:
        window_length = n - 1 if (n - 1) % 2 == 1 else max(n - 2, 5)
    if window_length < 5:
        window_length = 5

    force_smoothed = savgol_filter(force_detrended, window_length, 3)
    ankle_smoothed = savgol_filter(ankle_detrended, window_length, 3)

    lowcut = 0.3
    highcut = min(fs * 0.45, 4.5)
    if highcut <= lowcut:
        raise ValueError("Frequência de amostragem muito baixa para filtrar.")

    b, a = butter(4, [lowcut, highcut], btype="band", fs=fs)
    force_f = filtfilt(b, a, force_smoothed)
    ankle_f = filtfilt(b, a, ankle_smoothed)

    # 6) Picos
    peaks, _ = find_peaks(force_f, height=np.mean(force_f), distance=fs * 0.3)

    # 7) Derivadas (não usadas no gráfico, mas calculadas)
    force_deriv = np.gradient(force_f, dt)
    ankle_deriv = np.gradient(ankle_f, dt)

    # 8) FFT
    N = len(force_f)
    freqs = np.fft.rfftfreq(N, d=dt)
    fft_force = np.abs(np.fft.rfft(force_f - np.mean(force_f)))
    fft_ankle = np.abs(np.fft.rfft(ankle_f - np.mean(ankle_f)))

    # 9) Estatísticas
    stats = {
        "fs": float(fs),
        "n_samples": int(N),
        "force_mean": float(np.mean(force_f)),
        "force_max": float(np.max(force_f)),
        "force_min": float(np.min(force_f)),
        "ankle_mean": float(np.mean(ankle_f)),
        "ankle_max": float(np.max(ankle_f)),
        "ankle_min": float(np.min(ankle_f)),
        "num_steps": int(len(peaks)),
    }

    plots = {}

    # 10) Gráfico 1 – Sinais filtrados no tempo
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    time = df["Timestamp"]

    ax1.plot(time, force_f, label=label_force, linewidth=1.2)
    ax1.plot(time, ankle_f, label=label_ankle, linewidth=1.2)

    if len(peaks) > 0:
        ax1.plot(
            time.iloc[peaks],
            force_f[peaks],
            "o",
            label="Picos (≈ passos)",
            markersize=4,
        )

    ax1.set_title("Sinais filtrados no tempo")
    ax1.set_xlabel("Tempo")
    ax1.set_ylabel("Amplitude (normalizada)")
    ax1.legend()
    ax1.tick_params(axis="x", rotation=30)

    # --------- AJUSTE DO EIXO Y (de 0,5 em 0,5) ---------
    ymin = float(min(force_f.min(), ankle_f.min()))
    ymax = float(max(force_f.max(), ankle_f.max()))

    # Se o range for muito pequeno, abre uma janela de ±0,5 em torno do centro
    if abs(ymax - ymin) < 1.0:
        center = 0.5 * (ymin + ymax)
        ymin = center - 0.5
        ymax = center + 0.5

    step = 0.5  # espaçamento entre ticks

    # Arredonda limites para múltiplos de 0,5
    y_min_tick = np.floor(ymin / step) * step
    y_max_tick = np.ceil(ymax / step) * step

    ax1.set_ylim(y_min_tick, y_max_tick)

    # Gera ticks de 0,5 em 0,5
    yticks = np.arange(y_min_tick, y_max_tick + step * 0.5, step)
    ax1.set_yticks(yticks)
    # ----------------------------------------------------

    plt.tight_layout()

    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig1)
    buf1.seek(0)
    plots["time_domain"] = base64.b64encode(buf1.read()).decode("utf-8")

    # 11) Gráfico 2 – FFT
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(freqs, fft_force, label=label_fft_force)
    ax2.plot(freqs, fft_ankle, label=label_fft_ankle)
    ax2.set_xlim(0, 15)
    ax2.set_title("Espectro de frequência (FFT)")
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.legend()
    plt.tight_layout()

    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig2)
    buf2.seek(0)
    plots["fft"] = base64.b64encode(buf2.read()).decode("utf-8")

    return plots, stats
