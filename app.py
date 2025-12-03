# app.py
import os
import io
import base64
import re
import unicodedata

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # backend sem janela gráfica
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks, detrend, savgol_filter

from flask import Flask, render_template, request
def read_csv_safely(file_storage):
    """
    Tenta ler o CSV com diferentes codificações
    para aceitar arquivos salvos em UTF-8 e ANSI/latin-1.
    """
    encodings_to_try = ["utf-8", "latin-1", "windows-1252"]

    last_error = None
    for enc in encodings_to_try:
        try:
            # garante que sempre começa a ler do início
            file_storage.seek(0)
        except Exception:
            pass

        try:
            return pd.read_csv(file_storage, encoding=enc)
        except Exception as e:
            last_error = e

    raise ValueError(f"Erro ao ler CSV com diferentes codificações: {last_error}")

# --------------------------------------------------------
# CONFIG FLASK
# --------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB


# --------------------------------------------------------
# FUNÇÃO: PARSE ROBUSTO DO TIMESTAMP
# --------------------------------------------------------
def parse_timestamp_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Garante que exista uma coluna 'Timestamp' em formato datetime,
    aceitando vários formatos diferentes.

    - Tenta encontrar variações de nome (timestamp, TIMESTAMP, etc.)
    - Tenta converter automaticamente usando pandas.to_datetime
    - Faz uma limpeza básica nas strings se necessário
    """

    # 1) Garante que exista uma coluna chamada Timestamp (case-insensitive)
    if "Timestamp" not in df.columns:
        possiveis = [c for c in df.columns if c.strip().lower() == "timestamp"]
        if possiveis:
            df = df.rename(columns={possiveis[0]: "Timestamp"})
        else:
            raise ValueError(
                "O arquivo CSV deve conter uma coluna chamada 'Timestamp' "
                "(por exemplo: Timestamp, timestamp, TIMESTAMP)."
            )

    # 2) Primeira tentativa: conversão direta
    ts = pd.to_datetime(
        df["Timestamp"],
        errors="coerce",       # coloca NaT quando não consegue converter
        dayfirst=True,         # trata 14/12/2025 como 14 de dezembro
        infer_datetime_format=True
    )

    # 3) Se quase tudo falhou, tenta limpar a string e converter de novo
    if ts.isna().mean() > 0.5:  # mais de 50% deu ruim, vamos tentar limpar
        ts_str = (
            df["Timestamp"]
            .astype(str)
            # remove caracteres muito estranhos mantendo dígitos, separadores e 'T'
            .str.replace(r"[^0-9:/\-\s\.T]", "", regex=True)
            .str.strip()
        )
        ts = pd.to_datetime(
            ts_str,
            errors="coerce",
            dayfirst=True,
            infer_datetime_format=True
        )

    # 4) Se ainda assim tudo NaT, dispara erro amigável
    if ts.isna().all():
        raise ValueError(
            "A coluna 'Timestamp' contém valores inválidos ou em formato incorreto. "
            "Certifique-se de que os horários estejam em um formato de data/hora válido "
            "(ex: '14:17:20', '14/12/2025 17:30:22', '2025-12-14T17:30:22')."
        )

    # Remove linhas que não puderam ser convertidas (se houver poucas)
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
# NORMALIZAÇÃO E DETECÇÃO FLEXÍVEL DAS COLUNAS DE SINAL
# --------------------------------------------------------
def normalize_col(name: str) -> str:
    """
    Normaliza o nome da coluna:
    - tira espaços nas pontas
    - remove acentos (ç, ã, á, ê, etc)
    - deixa tudo minúsculo
    - troca espaços por underline
    - remove símbolos estranhos (parênteses, etc)
    Ex:
      'Peso (kg)'            -> 'peso_kg'
      'Força_flexão_perna'   -> 'forca_flexao_perna'
      'Ângulo_joelho_graus'  -> 'angulo_joelho_graus'
    """
    name = name.strip()
    # remove acentos
    name = ''.join(
        ch for ch in unicodedata.normalize('NFD', name)
        if unicodedata.category(ch) != 'Mn'
    )
    name = name.lower()
    name = name.replace(' ', '_')
    # remove tudo que não for letra, número ou _
    name = re.sub(r'[^0-9a-z_]', '', name)
    return name


def detectar_colunas_sinais(df: pd.DataFrame):
    """
    Tenta achar as colunas de sinal de forma flexível.
    1) Procura pelos pares conhecidos (peso/dorsiflexão ou força/ângulo),
       ignorando acentos e pequenas variações de nome.
    2) Se não achar, pega as duas primeiras colunas numéricas.
    """
    # mapa: nome_normalizado -> nome_original
    norm_map = {normalize_col(c): c for c in df.columns}

    # pares conhecidos em forma normalizada
    pares_conhecidos = [
        # planilhas de marcha com peso e dorsiflexão
        (['peso_kg', 'peso'], ['dorsiflexao']),
        # planilhas com força de flexão/extensão e ângulo do joelho/pé
        (
            ['forca_flexao_perna', 'forca_extensao_joelho', 'forca_extensao', 'forca_joelho', 'forca'],
            ['angulo_joelho_graus', 'angulo_joelho', 'angulo_pe_graus', 'angulo_pe']
        ),
    ]

    for poss_a, poss_b in pares_conhecidos:
        col_a = next((norm_map[n] for n in poss_a if n in norm_map), None)
        col_b = next((norm_map[n] for n in poss_b if n in norm_map), None)
        if col_a and col_b:
            return col_a, col_b

    # se não achou pelos nomes, pega as duas primeiras colunas numéricas
    numeric_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    if len(numeric_cols) >= 2:
        return numeric_cols[0], numeric_cols[1]

    # último caso: realmente não tem o que usar
    raise ValueError(
        "Não foi possível encontrar colunas de sinal automaticamente. "
        "Verifique se o arquivo possui pelo menos duas colunas numéricas "
        "representando força/peso e ângulo/dorsiflexão."
    )


# --------------------------------------------------------
# FUNÇÃO DE ANÁLISE
# --------------------------------------------------------
def analyze_csv(file_storage):
    # 1) Leitura do CSV (sem parse_dates aqui)
    try:
        file_storage.stream.seek(0)  # garante que vamos ler do início
    except Exception:
        pass

    try:
       df = read_csv_safely(file_storage)
    except Exception as e:
        raise ValueError(f"Erro ao ler o CSV: {e}")

    # 2) Converte Timestamp de forma robusta
    df = parse_timestamp_column(df)
    df = df.sort_values("Timestamp").reset_index(drop=True)

    # 3) Detecta de forma flexível quais colunas de sinal usar
    force_col, angle_col = detectar_colunas_sinais(df)

    label_force = f"Força filtrada ({force_col})"
    label_angle = f"Ângulo filtrado ({angle_col})"

    # 4) Sinais em numpy
    try:
        force = df[force_col].astype(float).values
        angle = df[angle_col].astype(float).values
    except Exception:
        raise ValueError(
            f"As colunas selecionadas para os sinais não são numéricas: "
            f"'{force_col}' e '{angle_col}'. Verifique o arquivo."
        )

    if len(force) < 10:
        raise ValueError("Sinal muito curto para análise (menos de 10 amostras).")

    # 5) Frequência de amostragem
    dt = df["Timestamp"].diff().dt.total_seconds().mean()
    if dt is None or np.isnan(dt) or dt <= 0:
        raise ValueError("Não foi possível estimar o intervalo de tempo (dt) a partir do Timestamp.")
    fs = 1.0 / dt

    # --------------------------------------------------------
    # 6) PRÉ-PROCESSAMENTO (detrend + suavização + filtro banda)
    # --------------------------------------------------------
    force_detr = detrend(force)
    angle_detr = detrend(angle)

    # janela Savitzky–Golay básica (~0,15 s)
    win_sg = max(int(fs * 0.15), 7)
    if win_sg % 2 == 0:
        win_sg += 1
    if win_sg >= len(force_detr):
        win_sg = len(force_detr) - 1 if (len(force_detr) - 1) % 2 == 1 else max(len(force_detr) - 2, 5)
    if win_sg < 5:
        win_sg = 5

    force_smooth = savgol_filter(force_detr, win_sg, 3)
    angle_smooth = savgol_filter(angle_detr, win_sg, 3)

    # Filtro Butterworth passa-banda típico de marcha
    lowcut = 0.3
    highcut = min(fs * 0.45, 6.0)  # até ~6 Hz
    if highcut <= lowcut:
        raise ValueError("Frequência de amostragem muito baixa para aplicar o filtro passa-banda.")

    b, a = butter(4, [lowcut, highcut], btype="band", fs=fs)
    force_f = filtfilt(b, a, force_smooth)
    angle_f = filtfilt(b, a, angle_smooth)

    # --------------------------------------------------------
    # 7) DETECÇÃO DE PASSOS (picos na força)
    # --------------------------------------------------------
    min_dist = max(int(fs * 0.3), 1)  # pelo menos 0,3 s entre passos
    peaks, _ = find_peaks(force_f, distance=min_dist)

    # --------------------------------------------------------
    # 8) SINAL PARA VISUALIZAÇÃO – SUAVIZA SEM NORMALIZAR
    #     (mantém a escala real para não “apagar” valores pequenos)
    # --------------------------------------------------------
    win_vis = max(int(fs * 0.20), 7)
    if win_vis % 2 == 0:
        win_vis += 1
    if win_vis >= len(force_f):
        win_vis = len(force_f) - 1 if (len(force_f) - 1) % 2 == 1 else max(len(force_f) - 2, 5)
    if win_vis < 5:
        win_vis = 5

    try:
        force_plot = savgol_filter(force_f, win_vis, 3)
        angle_plot = savgol_filter(angle_f, win_vis, 3)
    except ValueError:
        force_plot = force_f
        angle_plot = angle_f

    # --------------------------------------------------------
    # 9) FFT
    # --------------------------------------------------------
    N = len(force_f)
    freqs = np.fft.rfftfreq(N, d=dt)
    fft_force = np.abs(np.fft.rfft(force_f - np.mean(force_f)))
    fft_angle = np.abs(np.fft.rfft(angle_f - np.mean(angle_f)))

    # --------------------------------------------------------
    # 10) ESTATÍSTICAS
    # --------------------------------------------------------
    stats = {
        "fs": float(fs),
        "n_samples": int(N),
        "force_mean": float(np.mean(force_f)),
        "force_max": float(np.max(force_f)),
        "force_min": float(np.min(force_f)),
        "angle_mean": float(np.mean(angle_f)),
        "angle_max": float(np.max(angle_f)),
        "angle_min": float(np.min(angle_f)),
        "num_steps": int(len(peaks)),
    }

    # Compatibilidade com HTML antigo: knee = força, ankle = ângulo
    stats["knee_mean"] = stats["force_mean"]
    stats["knee_max"] = stats["force_max"]
    stats["knee_min"] = stats["force_min"]

    stats["ankle_mean"] = stats["angle_mean"]
    stats["ankle_max"] = stats["angle_max"]
    stats["ankle_min"] = stats["angle_min"]

    plots = {}

    # --------------------------------------------------------
    # 11) GRÁFICO 1 – SINAIS NO TEMPO
    # --------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    time = df["Timestamp"]

    ax1.plot(time, force_plot, label=label_force, linewidth=1.2)
    ax1.plot(time, angle_plot, label=label_angle, linewidth=1.2)

    if len(peaks) > 0:
        ax1.plot(
            time.iloc[peaks],
            force_plot[peaks],
            "o",
            label="Picos (≈ passos)",
            markersize=4,
        )

    ax1.set_title("Sinais filtrados no tempo")
    ax1.set_xlabel("Tempo")
    ax1.set_ylabel("Amplitude (unidades filtradas)")
    ax1.legend()
    ax1.tick_params(axis="x", rotation=30)

    # Ajuste automático do eixo Y para não “esmagar” valores pequenos
    ymin = float(min(force_plot.min(), angle_plot.min()))
    ymax = float(max(force_plot.max(), angle_plot.max()))
    if ymin == ymax:
        ymin -= 0.1
        ymax += 0.1
    margin = 0.1 * (ymax - ymin)
    ax1.set_ylim(ymin - margin, ymax + margin)

    plt.tight_layout()
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig1)
    buf1.seek(0)
    plots["time_domain"] = base64.b64encode(buf1.read()).decode("utf-8")

    # --------------------------------------------------------
    # 12) GRÁFICO 2 – FFT
    # --------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(freqs, fft_force, label="FFT Força (joelho/perna)")
    ax2.plot(freqs, fft_angle, label="FFT Ângulo joelho")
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


# --------------------------------------------------------
# ROTA DO DASHBOARD
# --------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def dashboard():
    plots = None
    stats = None
    error = None
    msg_success = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            error = "Nenhum arquivo foi enviado."
        else:
            try:
                plots, stats = analyze_csv(file)
                msg_success = "Dados processados com sucesso ✅"
            except Exception as e:
                error = str(e)

    return render_template(
        "dashboard.html",
        plots=plots,
        stats=stats,
        error=error,
        msg_success=msg_success,
    )


if __name__ == "__main__":
    app.run(debug=True)
