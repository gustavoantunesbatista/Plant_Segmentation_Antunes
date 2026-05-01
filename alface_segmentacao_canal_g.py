"""
╔══════════════════════════════════════════════════════════════════════╗
║         ANÁLISE DE CRESCIMENTO DE ALFACE — SEGMENTAÇÃO CANAL G       ║
║        Projeto: Monitoramento de crescimento via visão computacional ║
╚══════════════════════════════════════════════════════════════════════╝

DESCRIÇÃO:
    Segmenta e mede a área foliar de alface ao longo do tempo usando
    apenas o canal Green (G) da imagem BGR, com threshold automático
    (método de Otsu). Usa uma moeda de 2.7 cm como referência de escala.

DEPENDÊNCIAS:
    pip install opencv-python numpy matplotlib pandas

COMO USAR:
    1. Defina FOLDER_PATH com o caminho para sua pasta de imagens
    2. Defina PASTA_SAIDA com o caminho onde os resultados serão salvos
    3. Execute: python alface_segmentacao_canal_g.py

FORMATOS DE IMAGEM ACEITOS: .jpg, .png
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import math
import pandas as pd

# ======================================================================
# ⚙️  CONFIGURAÇÕES DO USUÁRIO — EDITE AQUI
# ======================================================================

# Pasta com as imagens de alface (ordene por data de captura)
FOLDER_PATH = './imagens'

# Pasta onde os resultados (CSV, gráficos, mosaico) serão salvos
PASTA_SAIDA = './resultados'

# Diâmetro real da moeda usada como referência de escala (em cm)
DIAMETRO_MOEDA_CM = 2.7

# ──────────────────────────────────────────────────────────────────────
# Configurações do mosaico (painel visual com todas as imagens)
# ──────────────────────────────────────────────────────────────────────
CRIAR_MOSAICO     = True   # True = gera o painel; False = pula
LARGURA_MINIATURA = 320    # Largura de cada miniatura no mosaico (px)
ALTURA_MINIATURA  = 240    # Altura de cada miniatura no mosaico (px)
COLUNAS_MOSAICO   = 5      # Número de colunas no mosaico

# ──────────────────────────────────────────────────────────────────────
# Tolerância para re-detecção da moeda nas imagens seguintes
# (distância máxima em pixels do centro detectado na 1ª imagem)
# ──────────────────────────────────────────────────────────────────────
TOLERANCIA_POSICAO_MOEDA = 40

# ======================================================================
# Variáveis internas (não edite)
# ======================================================================
ESCALA_CALIBRADA         = None
POSICAO_MOEDA_REFERENCIA = None

# ======================================================================
# SEGMENTAÇÃO POR CANAL G (GREEN)
# ======================================================================

def calcular_threshold_otsu_verde(img_bgr):
    """Calcula threshold ótimo usando método de Otsu no canal G."""
    canal_g = img_bgr[:, :, 1]
    threshold_otsu, _ = cv2.threshold(
        canal_g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return threshold_otsu, canal_g


def segmentar_canal_verde(img_bgr, threshold=None, usar_otsu=True,
                          ajuste_threshold=-15, debug=False):
    """
    Segmentação usando APENAS o canal Green (G).

    Estratégia:
    - Canal G tem valores ALTOS em plantas verdes
    - Canal G tem valores BAIXOS em solo escuro
    - Threshold separa automaticamente

    Parâmetros
    ----------
    threshold        : valor manual (0-255); ignorado se usar_otsu=True
    usar_otsu        : True = calcula threshold automaticamente
    ajuste_threshold : valor somado ao Otsu (negativo = mais sensível)
    debug            : imprime informações de diagnóstico
    """
    canal_g      = img_bgr[:, :, 1]
    canal_g_blur = cv2.GaussianBlur(canal_g, (5, 5), 0)

    if usar_otsu or threshold is None:
        threshold_calculado, mask = cv2.threshold(
            canal_g_blur, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        threshold_ajustado = max(0, threshold_calculado + ajuste_threshold)
        _, mask = cv2.threshold(
            canal_g_blur, threshold_ajustado, 255, cv2.THRESH_BINARY
        )
        if debug:
            print(f"  [OTSU] Threshold original : {threshold_calculado:.2f}")
            print(f"  [OTSU] Threshold ajustado : {threshold_ajustado:.2f} "
                  f"(ajuste: {ajuste_threshold})")
    else:
        _, mask = cv2.threshold(canal_g_blur, threshold, 255, cv2.THRESH_BINARY)
        threshold_ajustado = threshold
        if debug:
            print(f"  [MANUAL] Threshold usado: {threshold}")

    if debug:
        print(f"  [Canal G] Range : [{canal_g.min()}, {canal_g.max()}]")
        print(f"  [Canal G] Média : {canal_g.mean():.2f}")
        print(f"  [Segmentação] Pixels detectados: {cv2.countNonZero(mask)}")

    return mask, canal_g, threshold_ajustado


def remover_componentes_pequenos_otimizado(mask, min_area=300):
    """Remove ruído: componentes com área < min_area pixels."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    mask_limpa = np.zeros(mask.shape, dtype=np.uint8)
    for k in range(1, num_labels):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            mask_limpa[labels == k] = 255
    return mask_limpa


def selecionar_maior_componente(mask):
    """Seleciona APENAS o maior componente conexo (a alface principal)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if num_labels <= 1:
        return mask
    areas       = stats[1:, cv2.CC_STAT_AREA]
    maior_label = np.argmax(areas) + 1
    mask_maior  = np.zeros(mask.shape, dtype=np.uint8)
    mask_maior[labels == maior_label] = 255
    return mask_maior


def suavizar_bordas(mask, kernel_size=3):
    """Suaviza bordas da máscara final com operações morfológicas."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def pipeline_canal_verde(img_bgr, threshold=None, usar_otsu=True,
                         ajuste_threshold=-15, debug=False):
    """
    Pipeline completo de segmentação por Canal G.

    Etapas
    ------
    1. Extrai canal G
    2. Calcula threshold (Otsu ou manual)
    3. Ajusta threshold para maior sensibilidade
    4. Segmentação binária
    5. Remove ruído pequeno
    6. Seleciona maior componente
    7. Suaviza bordas

    Retorna
    -------
    mask_final, canal_g, threshold_usado, mascaras_intermediarias
    """
    if debug:
        print("\n" + "="*60)
        print("🌿 INICIANDO PIPELINE CANAL VERDE")
        print("="*60)

    mask_inicial, canal_g, threshold_usado = segmentar_canal_verde(
        img_bgr, threshold=threshold, usar_otsu=usar_otsu,
        ajuste_threshold=ajuste_threshold, debug=debug
    )

    mask_limpa = remover_componentes_pequenos_otimizado(mask_inicial, min_area=150)
    if debug:
        print(f"  [Limpeza]    Pixels após remoção de ruído: {cv2.countNonZero(mask_limpa)}")

    mask_maior = selecionar_maior_componente(mask_limpa)
    if debug:
        print(f"  [Seleção]    Pixels do maior componente  : {cv2.countNonZero(mask_maior)}")

    mask_final = suavizar_bordas(mask_maior, kernel_size=3)
    if debug:
        print(f"  [Suavização] Pixels finais               : {cv2.countNonZero(mask_final)}")
        print("="*60)

    mascaras_intermediarias = {
        'inicial': mask_inicial,
        'limpa'  : mask_limpa,
        'maior'  : mask_maior,
        'final'  : mask_final,
    }
    return mask_final, canal_g, threshold_usado, mascaras_intermediarias


# ======================================================================
# FUNÇÕES AUXILIARES
# ======================================================================

def calibrar_escala_com_moeda(img, posicao_esperada=None, tolerancia=40):
    """
    Detecta a moeda na imagem e calcula a escala (pixels/cm).

    Lógica de verificação de posição
    ---------------------------------
    • Se posicao_esperada é None  → 1ª imagem, aceita qualquer círculo
    • Se posicao_esperada existe  → filtra apenas círculos dentro da
      tolerância (distância euclidiana do centro esperado ≤ tolerancia px)
    • Se nenhum círculo passa    → retorna (None, None)

    Retorna
    -------
    (pixels_por_cm, (x, y, r))  ou  (None, None)
    """
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=30,
        param1=50, param2=30, minRadius=15, maxRadius=60
    )

    if circles is None:
        return None, None

    circles = np.round(circles[0, :]).astype("int")

    # ── Filtro de posição ─────────────────────────────────────────────
    if posicao_esperada is not None:
        x_esp, y_esp, _ = posicao_esperada
        candidatos = []
        for (x, y, r) in circles:
            distancia = math.sqrt((x - x_esp)**2 + (y - y_esp)**2)
            if distancia <= tolerancia:
                candidatos.append((x, y, r))
                print(f"   ✔ Círculo ({x},{y},r={r}) dist={distancia:.1f}px — ok")
            else:
                print(f"   ✘ Círculo ({x},{y},r={r}) dist={distancia:.1f}px — ignorado")

        if not candidatos:
            print(f"   ⚠️  Nenhum círculo na posição esperada "
                  f"({x_esp},{y_esp}) ± {tolerancia}px")
            return None, None

        circles = np.array(candidatos)
    # ── Fim filtro ────────────────────────────────────────────────────

    # Entre os candidatos, escolhe o com maior variância de Laplaciano
    melhor_circulo = None
    melhor_score   = 0

    for (x, y, r) in circles:
        mask_circulo = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask_circulo, (x, y), r, 255, -1)
        roi      = cv2.bitwise_and(gray, gray, mask=mask_circulo)
        variance = cv2.Laplacian(roi, cv2.CV_64F).var()
        if variance > melhor_score:
            melhor_score   = variance
            melhor_circulo = (x, y, r)

    if melhor_circulo is not None:
        x, y, r          = melhor_circulo
        diametro_pixels  = r * 2
        pixels_por_cm    = diametro_pixels / DIAMETRO_MOEDA_CM
        return pixels_por_cm, (x, y, r)

    return None, None


def pixels_para_centimetros(pixels_alface, pixels_por_cm):
    """Converte contagem de pixels em métricas reais (cm² e cm)."""
    area_cm2    = pixels_alface / (pixels_por_cm ** 2)
    diametro_cm = 2 * math.sqrt(area_cm2 / math.pi)
    lado_cm     = math.sqrt(area_cm2)
    return area_cm2, diametro_cm, lado_cm


# ======================================================================
# MODELO DE CRESCIMENTO — POLINÔMIO DE GRAU 3
# ======================================================================

def ajustar_polinomio_crescimento(areas_array, grau=3):
    """
    Ajusta um polinômio de grau especificado aos dados de área.

    Retorna
    -------
    polinomio    : função np.poly1d avaliável
    coeficientes : array com os coeficientes do polinômio
    """
    dias         = np.arange(len(areas_array))
    coeficientes = np.polyfit(dias, areas_array, grau)
    polinomio    = np.poly1d(coeficientes)
    return polinomio, coeficientes


def identificar_fases_crescimento_pixels(pixels_array):
    """
    Identifica fases de crescimento com base em pixels detectados.

    Critérios
    ---------
    - Inicial       : < 300.000 pixels
    - Intermediário : 300.000 – 400.000 pixels
    - Final         : > 400.000 pixels

    Uma vez atingida uma fase, não retrocede para fases anteriores.
    """
    fases                  = []
    atingiu_final          = False
    atingiu_intermediario  = False

    for pixels in pixels_array:
        if pixels >= 400000:
            atingiu_final = True
        elif pixels >= 300000:
            atingiu_intermediario = True

        if atingiu_final:
            fases.append('final')
        elif atingiu_intermediario:
            fases.append('intermediario')
        else:
            fases.append('inicial')

    return fases


# ======================================================================
# CALIBRAÇÃO INICIAL — usa a 1ª imagem para definir escala + posição
# ======================================================================

os.makedirs(PASTA_SAIDA, exist_ok=True)

# Monta lista ordenada por data de modificação
arquivos_com_caminho = []
for f in os.listdir(FOLDER_PATH):
    if f.lower().endswith(('.jpg', '.png')):
        full_path = os.path.join(FOLDER_PATH, f)
        arquivos_com_caminho.append((f, full_path))

arquivos_com_caminho.sort(key=lambda x: os.path.getmtime(x[1]))
image_files = [item[0] for item in arquivos_com_caminho]

# Carrega a primeira imagem para calibrar
primeira_imagem_path = os.path.join(FOLDER_PATH, image_files[0])
img_calibracao       = cv2.imread(primeira_imagem_path)

pixels_por_cm, circulo_ref = calibrar_escala_com_moeda(
    img_calibracao, posicao_esperada=None
)

if pixels_por_cm:
    ESCALA_CALIBRADA         = pixels_por_cm
    POSICAO_MOEDA_REFERENCIA = circulo_ref
    print(f"✅ Calibração Inicial: {ESCALA_CALIBRADA:.4f} pixels/cm")
    print(f"✅ Posição da moeda  : centro=({circulo_ref[0]}, {circulo_ref[1]}), "
          f"raio={circulo_ref[2]}px")
else:
    print("⚠️  Moeda não detectada na calibração inicial!")

# ======================================================================
# PROCESSAMENTO COM CANAL G
# ======================================================================

dados               = []
imagens_para_mosaico = []

print(f"\n🌱 Processando {len(image_files)} imagens com Canal G (Otimizado)")
print("="*80)
print("📊 Método: Segmentação por intensidade do canal Green")
print("   • Threshold automático (Otsu) ajustado -15 (mais sensível)")
print(f"   • Escala única: {ESCALA_CALIBRADA:.4f} px/cm (calibrada na 1ª imagem)")
print(f"   • Moeda verificada na posição de referência ± {TOLERANCIA_POSICAO_MOEDA}px")
print("="*80)

for i, image_file in enumerate(image_files):
    img_path = os.path.join(FOLDER_PATH, image_file)
    img      = cv2.imread(img_path)
    if img is None:
        print(f"   ⚠️  Não foi possível ler: {image_file}")
        continue

    print(f"\n[{i+1}/{len(image_files)}] {image_file}")

    # ──────────────────────────────────────────────────────────────────
    # Escala — sempre usa a calibrada na 1ª imagem
    # ──────────────────────────────────────────────────────────────────
    if not ESCALA_CALIBRADA:
        print(f"   ❌ SEM ESCALA CALIBRADA! Pulando...")
        continue
    escala_para_usar = ESCALA_CALIBRADA

    # ──────────────────────────────────────────────────────────────────
    # Detecção da moeda na imagem atual
    # ──────────────────────────────────────────────────────────────────
    print(f"   🔍 Verificando moeda na posição de referência...")
    _, circulo = calibrar_escala_com_moeda(
        img,
        posicao_esperada=POSICAO_MOEDA_REFERENCIA,
        tolerancia=TOLERANCIA_POSICAO_MOEDA
    )

    moeda_x_corr, moeda_y_corr, moeda_r_corr = None, None, None
    if circulo:
        moeda_x_corr, moeda_y_corr, moeda_r_corr = circulo
        print(f"   ✅ Moeda encontrada em ({moeda_x_corr}, {moeda_y_corr}), "
              f"raio={moeda_r_corr}px")
    else:
        print(f"   ℹ️  Moeda não detectada — não será removida da máscara")

    # ──────────────────────────────────────────────────────────────────
    # 🌿 Pipeline Canal G
    # ──────────────────────────────────────────────────────────────────
    mask_final, canal_g, threshold_usado, mascaras = pipeline_canal_verde(
        img,
        threshold=None,
        usar_otsu=True,
        ajuste_threshold=-15,
        debug=True
    )

    # Remove moeda da máscara
    if moeda_x_corr is not None:
        cv2.circle(mask_final,          (moeda_x_corr, moeda_y_corr), moeda_r_corr + 5, 0, -1)
        cv2.circle(mascaras['inicial'], (moeda_x_corr, moeda_y_corr), moeda_r_corr + 5, 0, -1)

    # ──────────────────────────────────────────────────────────────────
    # Cálculo de área
    # ──────────────────────────────────────────────────────────────────
    img_rgb       = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result        = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_final)
    alface_pixels = cv2.countNonZero(mask_final)

    area_cm2, diametro_cm, lado_cm = pixels_para_centimetros(
        alface_pixels, escala_para_usar
    )

    dados.append({
        'Imagem'                  : image_file,
        'Pixels_Alface'           : alface_pixels,
        'Area_cm2'                : round(area_cm2,    2),
        'Diametro_Equivalente_cm' : round(diametro_cm, 2),
        'Lado_Equivalente_cm'     : round(lado_cm,     2),
        'Threshold_G'             : round(threshold_usado, 2),
    })

    print(f"📏 Área: {area_cm2:.2f} cm² | Pixels: {alface_pixels:,} | "
          f"Threshold: {threshold_usado:.0f}")

    # ──────────────────────────────────────────────────────────────────
    # Visualização completa do pipeline
    # ──────────────────────────────────────────────────────────────────
    plt.figure(figsize=(20, 12))

    # --- Linha 1: Análise do Canal G ---
    plt.subplot(3, 5, 1)
    plt.imshow(img_rgb)
    if moeda_x_corr is not None:
        circle_patch = plt.Circle(
            (moeda_x_corr, moeda_y_corr), moeda_r_corr,
            color='yellow', fill=False, linewidth=2
        )
        plt.gca().add_patch(circle_patch)
    plt.title('1. Original\n(moeda marcada)', fontsize=11, fontweight='bold')
    plt.axis('off')

    plt.subplot(3, 5, 2)
    B = img[:, :, 0]; G = img[:, :, 1]; R = img[:, :, 2]
    canais_rgb = np.hstack([
        cv2.cvtColor(R, cv2.COLOR_GRAY2RGB),
        cv2.cvtColor(G, cv2.COLOR_GRAY2RGB),
        cv2.cvtColor(B, cv2.COLOR_GRAY2RGB),
    ])
    plt.imshow(canais_rgb, cmap='gray')
    plt.title('2. R | G | B', fontsize=11)
    plt.axis('off')

    plt.subplot(3, 5, 3)
    plt.imshow(canal_g, cmap='Greens')
    plt.title(f'3. Canal G\n[{canal_g.min()}-{canal_g.max()}]', fontsize=11)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')

    plt.subplot(3, 5, 4)
    plt.hist(canal_g.flatten(), bins=100, color='green',
             alpha=0.7, edgecolor='black')
    plt.axvline(x=threshold_usado, color='red', linestyle='--',
                linewidth=2.5, label=f'Threshold={threshold_usado:.0f}')
    plt.title('4. Histograma G', fontsize=11)
    plt.xlabel('Intensidade'); plt.ylabel('Pixels')
    plt.legend(fontsize=9); plt.grid(True, alpha=0.3)

    plt.subplot(3, 5, 5)
    canal_g_thresh = canal_g.copy()
    canal_g_thresh[canal_g_thresh <= threshold_usado] = 0
    canal_g_thresh[canal_g_thresh >  threshold_usado] = 255
    plt.imshow(canal_g_thresh, cmap='gray')
    plt.title(f'5. G > {threshold_usado:.0f}', fontsize=11)
    plt.axis('off')

    # --- Linha 2: Pipeline de processamento ---
    plt.subplot(3, 5, 6)
    plt.imshow(mascaras['inicial'], cmap='gray')
    plt.title('6. Segmentação Inicial', fontsize=11)
    plt.axis('off')

    plt.subplot(3, 5, 7)
    plt.imshow(mascaras['limpa'], cmap='gray')
    plt.title('7. Ruído Removido', fontsize=11)
    plt.axis('off')

    plt.subplot(3, 5, 8)
    plt.imshow(mascaras['maior'], cmap='gray')
    plt.title('8. Maior Componente', fontsize=11)
    plt.axis('off')

    # --- Linha 3: Resultados finais ---
    plt.subplot(3, 5, 9)
    plt.imshow(mask_final, cmap='gray')
    plt.title('9. Máscara Final', fontsize=11, fontweight='bold')
    plt.axis('off')

    plt.subplot(3, 5, 10)
    plt.imshow(result)
    plt.title(
        f'10. Resultado\n{area_cm2:.2f} cm²\n{alface_pixels:,} px',
        fontsize=10, fontweight='bold', color='darkgreen'
    )
    plt.axis('off')

    plt.subplot(3, 5, 11)
    comparacao = np.hstack([
        cv2.cvtColor(mascaras['inicial'], cv2.COLOR_GRAY2RGB),
        cv2.cvtColor(mask_final,          cv2.COLOR_GRAY2RGB),
    ])
    plt.imshow(comparacao)
    plt.title('11. Antes | Depois', fontsize=11)
    plt.axis('off')

    plt.subplot(3, 5, 12)
    img_contorno = img_rgb.copy()
    contornos, _ = cv2.findContours(
        mask_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(img_contorno, contornos, -1, (255, 0, 0), 3)
    plt.imshow(img_contorno)
    plt.title('12. Contorno Detectado', fontsize=11)
    plt.axis('off')

    plt.subplot(3, 5, 13)
    plt.axis('off')

    if alface_pixels < 300000:
        fase_str, fase_emoji = "INICIAL",       "🌱"
    elif alface_pixels < 400000:
        fase_str, fase_emoji = "INTERMEDIÁRIA", "🌿"
    else:
        fase_str, fase_emoji = "FINAL",         "🥬"

    texto_stats = f"""
  ESTATÍSTICAS:

  Fase: {fase_emoji} {fase_str}

  Área   : {area_cm2:.2f} cm²
  Pixels : {alface_pixels:,}

  Threshold G: {threshold_usado:.0f}
  (Otsu ajustado -15)

  Canal G:
  • Min  : {canal_g.min()}
  • Max  : {canal_g.max()}
  • Média: {canal_g.mean():.1f}

  Escala: {escala_para_usar:.2f} px/cm
    """
    plt.text(0.1, 0.5, texto_stats, fontsize=9, family='monospace',
             verticalalignment='center')
    plt.title('13. Estatísticas', fontsize=11, fontweight='bold')

    plt.suptitle(
        f'Pipeline Canal G Otimizado - Dia {i+1} - {image_file}',
        fontsize=14, fontweight='bold', y=0.995
    )
    plt.tight_layout()
    plt.show()

    # ──────────────────────────────────────────────────────────────────
    # Mosaico
    # ──────────────────────────────────────────────────────────────────
    if CRIAR_MOSAICO:
        thumb = cv2.resize(result, (LARGURA_MINIATURA, ALTURA_MINIATURA))
        cv2.rectangle(thumb, (0, 0),
                      (LARGURA_MINIATURA - 1, ALTURA_MINIATURA - 1),
                      (100, 100, 100), 1)
        cv2.putText(thumb, f"Dia {i+1}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(thumb, f"{area_cm2:.1f} cm2",
                    (10, ALTURA_MINIATURA - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        imagens_para_mosaico.append(thumb)

print("\n✅ Processamento concluído!")

# ======================================================================
# SALVAR MOSAICO
# ======================================================================
caminho_mosaico = None
if CRIAR_MOSAICO and imagens_para_mosaico:
    num_imgs = len(imagens_para_mosaico)
    linhas   = math.ceil(num_imgs / COLUNAS_MOSAICO)
    mosaico  = np.zeros(
        (linhas * ALTURA_MINIATURA, COLUNAS_MOSAICO * LARGURA_MINIATURA, 3),
        dtype=np.uint8
    )
    for idx, img_thumb in enumerate(imagens_para_mosaico):
        col      = idx % COLUNAS_MOSAICO
        lin      = idx // COLUNAS_MOSAICO
        y_offset = lin * ALTURA_MINIATURA
        x_offset = col * LARGURA_MINIATURA
        mosaico[y_offset:y_offset+ALTURA_MINIATURA,
                x_offset:x_offset+LARGURA_MINIATURA] = img_thumb

    caminho_mosaico = os.path.join(PASTA_SAIDA, 'MOSAICO_CANAL_G.jpg')
    cv2.imwrite(caminho_mosaico, cv2.cvtColor(mosaico, cv2.COLOR_RGB2BGR))
    print(f"📊 Mosaico salvo: {caminho_mosaico}")

# ======================================================================
# ANÁLISE ESTATÍSTICA
# ======================================================================
df = pd.DataFrame(dados)
print("\n📈 RESUMO DOS RESULTADOS:")
print("="*80)
print(df.to_string(index=False))

print(f"\n📊 ESTATÍSTICAS:")
print(f"Menor área      : {df['Area_cm2'].min():.2f} cm²")
print(f"Maior área      : {df['Area_cm2'].max():.2f} cm²")
print(f"Área média      : {df['Area_cm2'].mean():.2f} cm²")
print(f"Desvio padrão   : {df['Area_cm2'].std():.2f} cm²")
print(f"Crescimento total: {df['Area_cm2'].max() - df['Area_cm2'].min():.2f} cm²")
print(f"\nMenor pixels    : {df['Pixels_Alface'].min():,}")
print(f"Maior pixels    : {df['Pixels_Alface'].max():,}")
print(f"\nThreshold G médio: {df['Threshold_G'].mean():.2f}")
print(f"Threshold G (min-max): [{df['Threshold_G'].min():.0f}, "
      f"{df['Threshold_G'].max():.0f}]")

# ======================================================================
# IDENTIFICAR FASES DE CRESCIMENTO
# ======================================================================
fases      = identificar_fases_crescimento_pixels(df['Pixels_Alface'].values)
df['Fase'] = fases
df_inicial = df[df['Fase'] == 'inicial']
df_inter   = df[df['Fase'] == 'intermediario']
df_final   = df[df['Fase'] == 'final']

# ======================================================================
# AJUSTE POLINOMIAL DE GRAU 3
# ======================================================================
polinomio, coeficientes = ajustar_polinomio_crescimento(
    df['Area_cm2'].values, grau=3
)

print("\n📈 FUNÇÃO POLINOMIAL DE CRESCIMENTO (Grau 3):")
print("="*80)
print(polinomio)
print("\nCoeficientes:")
for idx_c, coef in enumerate(coeficientes):
    print(f"  a{len(coeficientes)-idx_c-1} = {coef:.6f}")
print("="*80)

print("\n🌱 FASES DE CRESCIMENTO IDENTIFICADAS:")
print("="*80)
print("Critérios: Inicial <300k px | Intermediária 300k–400k px | Final >400k px")
print("="*80)
for i, (pixels, area, fase) in enumerate(
    zip(df['Pixels_Alface'], df['Area_cm2'], fases)
):
    emoji = ('🌱' if fase == 'inicial'
             else ('🌿' if fase == 'intermediario' else '🥬'))
    print(f"Dia {i+1:>3}: {pixels:>8,} px ({area:>6.2f} cm²) — "
          f"{emoji} {fase.upper()}")

# ======================================================================
# GRÁFICOS COM FASES DESTACADAS E AJUSTE POLINOMIAL
# ======================================================================
caminho_grafico  = None
caminho_dist_g   = None

if len(df) > 1:
    dias = np.arange(1, len(df) + 1)
    df['Crescimento_Diario_Pct'] = df['Area_cm2'].pct_change() * 100
    df['Crescimento_Diario_Pct'] = df['Crescimento_Diario_Pct'].fillna(0)

    cores_fases = {
        'inicial'      : '#90EE90',
        'intermediario': '#228B22',
        'final'        : '#FFD700',
    }

    plt.figure(figsize=(20, 10))

    # ── Gráfico 1: Crescimento com fases e ajuste polinomial ──────────
    plt.subplot(2, 3, 1)
    plt.plot(dias, df['Area_cm2'], 'ko-', linewidth=2,
             markersize=8, label='Dados Reais', zorder=3)

    for idx_f in range(len(dias) - 1):
        cor = cores_fases[fases[idx_f]]
        plt.fill_between(
            [dias[idx_f], dias[idx_f+1]], 0,
            max(df['Area_cm2']) * 1.1,
            color=cor, alpha=0.15, zorder=1
        )
    plt.fill_between(
        [dias[-1], dias[-1] + 0.5], 0, max(df['Area_cm2']) * 1.1,
        color=cores_fases[fases[-1]], alpha=0.15, zorder=1
    )

    dias_suave    = np.linspace(0, len(df) - 1, 300)
    areas_ajustadas = polinomio(dias_suave)
    plt.plot(dias_suave + 1, areas_ajustadas, 'r-', linewidth=2.5,
             label='Ajuste Polinomial (grau 3)', zorder=2)

    from matplotlib.patches import Patch
    legenda_fases = [
        Patch(facecolor=cores_fases['inicial'],       alpha=0.5,
              label='Fase Inicial (<300k px)'),
        Patch(facecolor=cores_fases['intermediario'], alpha=0.5,
              label='Fase Intermediária (300k–400k px)'),
        Patch(facecolor=cores_fases['final'],         alpha=0.5,
              label='Fase Final (>400k px)'),
    ]
    plt.title('Crescimento da Área com Ajuste Polinomial (Grau 3)\n'
              '(Segmentação Canal G Otimizado)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Tempo (dias)', fontsize=12)
    plt.ylabel('Área (cm²)', fontsize=12)
    plt.grid(True, alpha=0.3, zorder=0)
    plt.legend(handles=legenda_fases, loc='upper left', fontsize=9)

    # ── Gráfico 2: Pixels detectados ─────────────────────────────────
    plt.subplot(2, 3, 2)
    cores_pixels = [cores_fases[f] for f in fases]
    plt.scatter(dias, df['Pixels_Alface'], c=cores_pixels, s=100,
                edgecolors='black', linewidths=1.5, zorder=3)
    plt.plot(dias, df['Pixels_Alface'], 'k-', linewidth=1.5,
             alpha=0.3, zorder=2)
    plt.title('Pixels Detectados por Fase\n(Canal G, threshold -15)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Tempo (dias)', fontsize=12)
    plt.ylabel('Pixels', fontsize=12)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, p: f'{int(x):,}')
    )

    # ── Gráfico 3: Taxa de crescimento ───────────────────────────────
    plt.subplot(2, 3, 3)
    cores = ['green' if x >= 0 else 'red'
             for x in df['Crescimento_Diario_Pct']]
    plt.bar(dias[1:], df['Crescimento_Diario_Pct'][1:],
            color=cores[1:], alpha=0.7, edgecolor='black')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.title('Taxa de Crescimento Diário', fontsize=14, fontweight='bold')
    plt.xlabel('Tempo (dias)', fontsize=12)
    plt.ylabel('Crescimento (%)', fontsize=12)
    plt.grid(True, alpha=0.3)

    # ── Gráfico 4: Evolução do threshold ─────────────────────────────
    plt.subplot(2, 3, 4)
    plt.plot(dias, df['Threshold_G'], 'mo-', linewidth=2, markersize=8)
    plt.axhline(y=df['Threshold_G'].mean(), color='red', linestyle='--',
                linewidth=2,
                label=f'Média = {df["Threshold_G"].mean():.1f}')
    plt.fill_between(
        dias,
        df['Threshold_G'].mean() - df['Threshold_G'].std(),
        df['Threshold_G'].mean() + df['Threshold_G'].std(),
        alpha=0.2, color='red', label='±1 Desvio Padrão'
    )
    plt.title('Evolução do Threshold (Otsu -15)\nCanal G',
              fontsize=14, fontweight='bold')
    plt.xlabel('Tempo (dias)', fontsize=12)
    plt.ylabel('Threshold', fontsize=12)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)

    # ── Gráfico 5: Correlação pixels vs área ─────────────────────────
    plt.subplot(2, 3, 5)
    scatter = plt.scatter(df['Pixels_Alface'], df['Area_cm2'],
                          s=100, c=dias, cmap='viridis',
                          edgecolors='black', linewidths=1.5)
    if len(df) > 1:
        z     = np.polyfit(df['Pixels_Alface'], df['Area_cm2'], 1)
        p_fit = np.poly1d(z)
        x_tend = np.linspace(
            df['Pixels_Alface'].min(), df['Pixels_Alface'].max(), 100
        )
        plt.plot(x_tend, p_fit(x_tend), "r--", linewidth=2, alpha=0.7,
                 label=f'y={z[0]:.5f}x+{z[1]:.2f}')
    plt.colorbar(scatter, label='Dia')
    plt.title('Correlação:\nPixels vs Área',
              fontsize=14, fontweight='bold')
    plt.xlabel('Pixels Detectados', fontsize=12)
    plt.ylabel('Área (cm²)', fontsize=12)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, p: f'{int(x):,}')
    )

    # ── Gráfico 6: Crescimento acumulado ─────────────────────────────
    plt.subplot(2, 3, 6)
    crescimento_acumulado = df['Area_cm2'] - df['Area_cm2'].iloc[0]
    plt.fill_between(dias, 0, crescimento_acumulado,
                     alpha=0.3, color='green')
    plt.plot(dias, crescimento_acumulado, 'g-', linewidth=2.5,
             marker='o', markersize=8)
    plt.title('Crescimento Acumulado\n(desde o início)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Tempo (dias)', fontsize=12)
    plt.ylabel('Crescimento (cm²)', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    caminho_grafico = os.path.join(PASTA_SAIDA, 'analise_completa_canal_G.png')
    plt.savefig(caminho_grafico, dpi=300, bbox_inches='tight')
    print(f"\n📊 Gráfico salvo em: {caminho_grafico}")
    plt.show()

# ======================================================================
# GRÁFICO ADICIONAL: DISTRIBUIÇÃO DO CANAL G POR FASE
# ======================================================================
if len(df) > 1:
    print("\n📊 Gerando análise de distribuição do Canal G por fase...")
    valores_g_por_fase = {'inicial': [], 'intermediario': [], 'final': []}

    for idx, (image_file, fase) in enumerate(
        zip(image_files[:len(df)], fases)
    ):
        img_path = os.path.join(FOLDER_PATH, image_file)
        img      = cv2.imread(img_path)
        if img is None:
            continue
        canal_g = img[:, :, 1]
        valores_g_por_fase[fase].extend(canal_g.flatten().tolist())

    plt.figure(figsize=(16, 5))

    plt.subplot(1, 3, 1)
    if valores_g_por_fase['inicial']:
        plt.hist(valores_g_por_fase['inicial'], bins=50, alpha=0.7,
                 color='lightgreen', label='Inicial',
                 edgecolor='black', density=True)
        media_i = np.mean(valores_g_por_fase['inicial'])
        plt.axvline(x=media_i, color='darkgreen', linestyle='--',
                    linewidth=2, label=f'Média={media_i:.1f}')
    plt.title('Distribuição Canal G\n🌱 Fase Inicial (<300k px)',
              fontsize=13, fontweight='bold')
    plt.xlabel('Intensidade G', fontsize=11)
    plt.ylabel('Densidade', fontsize=11)
    plt.legend(fontsize=9); plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    if valores_g_por_fase['intermediario']:
        plt.hist(valores_g_por_fase['intermediario'], bins=50, alpha=0.7,
                 color='darkgreen', label='Intermediário',
                 edgecolor='black', density=True)
        media_m = np.mean(valores_g_por_fase['intermediario'])
        plt.axvline(x=media_m, color='black', linestyle='--',
                    linewidth=2, label=f'Média={media_m:.1f}')
    plt.title('Distribuição Canal G\n🌿 Fase Intermediária (300k–400k px)',
              fontsize=13, fontweight='bold')
    plt.xlabel('Intensidade G', fontsize=11)
    plt.ylabel('Densidade', fontsize=11)
    plt.legend(fontsize=9); plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    if valores_g_por_fase['final']:
        plt.hist(valores_g_por_fase['final'], bins=50, alpha=0.7,
                 color='gold', label='Final',
                 edgecolor='black', density=True)
        media_f = np.mean(valores_g_por_fase['final'])
        plt.axvline(x=media_f, color='darkorange', linestyle='--',
                    linewidth=2, label=f'Média={media_f:.1f}')
    plt.title('Distribuição Canal G\n🥬 Fase Final (>400k px)',
              fontsize=13, fontweight='bold')
    plt.xlabel('Intensidade G', fontsize=11)
    plt.ylabel('Densidade', fontsize=11)
    plt.legend(fontsize=9); plt.grid(True, alpha=0.3)

    plt.tight_layout()
    caminho_dist_g = os.path.join(PASTA_SAIDA, 'distribuicao_canal_G_por_fase.png')
    plt.savefig(caminho_dist_g, dpi=300, bbox_inches='tight')
    print(f"📊 Gráfico de distribuição salvo em: {caminho_dist_g}")
    plt.show()

# ======================================================================
# SALVAR CSV
# ======================================================================
csv_path = os.path.join(PASTA_SAIDA, 'dados_alface_canal_G.csv')
df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\n💾 Dados salvos em: {csv_path}")

# ======================================================================
# SALVAR CSV EXPANDIDO COM MÉTRICAS
# ======================================================================
df_expandido = df.copy()
df_expandido['Dia']                     = range(1, len(df) + 1)
df_expandido['Crescimento_Absoluto_cm2'] = df_expandido['Area_cm2'].diff().fillna(0)
df_expandido['Crescimento_Pixels']       = df_expandido['Pixels_Alface'].diff().fillna(0)
df_expandido['Crescimento_Acumulado_cm2'] = (
    df_expandido['Area_cm2'] - df_expandido['Area_cm2'].iloc[0]
)
df_expandido['Crescimento_Acumulado_px'] = (
    df_expandido['Pixels_Alface'] - df_expandido['Pixels_Alface'].iloc[0]
)

csv_expandido_path = os.path.join(PASTA_SAIDA, 'dados_alface_canal_G_expandido.csv')
df_expandido.to_csv(csv_expandido_path, index=False, encoding='utf-8-sig')
print(f"💾 Dados expandidos salvos em: {csv_expandido_path}")

# ======================================================================
# RELATÓRIO FINAL
# ======================================================================
print("\n" + "="*80)
print("📊 RELATÓRIO FINAL — SEGMENTAÇÃO POR CANAL G OTIMIZADO")
print("="*80)

print("\n🔬 METODOLOGIA APLICADA:")
print("   1. Extração do Canal Green (G) do espaço BGR")
print("   2. Suavização Gaussiana (kernel 5×5)")
print("   3. Threshold automático (Método de Otsu)")
print("   4. Ajuste de threshold (-15 para maior sensibilidade)")
print("   5. Remoção de componentes pequenos (ruído)")
print("   6. Seleção do maior componente (alface principal)")
print("   7. Suavização final das bordas")

print("\n📊 ESTATÍSTICAS DO THRESHOLD (OTSU -15):")
print(f"   • Threshold médio : {df['Threshold_G'].mean():.2f}")
print(f"   • Desvio padrão   : {df['Threshold_G'].std():.2f}")
print(f"   • Mínimo          : {df['Threshold_G'].min():.0f}")
print(f"   • Máximo          : {df['Threshold_G'].max():.0f}")
print(f"   • Variação        : {df['Threshold_G'].max() - df['Threshold_G'].min():.0f}")

print("\n📈 RESULTADOS DO EXPERIMENTO:")
print(f"   • Total de imagens processadas: {len(df)}")
print(f"   • Área inicial   : {df['Area_cm2'].iloc[0]:.2f} cm²")
print(f"   • Área final     : {df['Area_cm2'].iloc[-1]:.2f} cm²")
print(f"   • Crescimento total: {df['Area_cm2'].iloc[-1] - df['Area_cm2'].iloc[0]:.2f} cm²")
print(f"   • Crescimento %  : "
      f"{((df['Area_cm2'].iloc[-1] / df['Area_cm2'].iloc[0]) - 1) * 100:.1f}%")
print(f"   • Taxa crescimento médio: "
      f"{df['Crescimento_Diario_Pct'][1:].mean():.2f}% ao dia")
print(f"   • Área máxima detectada : {df['Area_cm2'].max():.2f} cm²")
print(f"   • Pixels inicial : {df['Pixels_Alface'].iloc[0]:,}")
print(f"   • Pixels final   : {df['Pixels_Alface'].iloc[-1]:,}")
print(f"   • Cresc. em pixels: "
      f"{df['Pixels_Alface'].iloc[-1] - df['Pixels_Alface'].iloc[0]:,}")

print("\n🌱 DISTRIBUIÇÃO POR FASES:")
print(f"   • Fase Inicial       (<300k px): {len(df_inicial)} imagens")
if len(df_inicial) > 0:
    print(f"      - Área média   : {df_inicial['Area_cm2'].mean():.2f} cm²")
    print(f"      - Pixels médio : {df_inicial['Pixels_Alface'].mean():,.0f}")
    print(f"      - Threshold    : {df_inicial['Threshold_G'].mean():.2f}")
print(f"   • Fase Intermediária (300k–400k px): {len(df_inter)} imagens")
if len(df_inter) > 0:
    print(f"      - Área média   : {df_inter['Area_cm2'].mean():.2f} cm²")
    print(f"      - Pixels médio : {df_inter['Pixels_Alface'].mean():,.0f}")
    print(f"      - Threshold    : {df_inter['Threshold_G'].mean():.2f}")
print(f"   • Fase Final         (>400k px): {len(df_final)} imagens")
if len(df_final) > 0:
    print(f"      - Área média   : {df_final['Area_cm2'].mean():.2f} cm²")
    print(f"      - Pixels médio : {df_final['Pixels_Alface'].mean():,.0f}")
    print(f"      - Threshold    : {df_final['Threshold_G'].mean():.2f}")

print("\n💡 OBSERVAÇÕES:")
print("   • Canal G isolado é suficiente para segmentação de alface")
print("   • Método de Otsu adapta threshold automaticamente por imagem")
print("   • Ajuste -15 captura mais verde nas fases avançadas")
print("   • Escala única da 1ª imagem garante consistência entre todas")
print("   • Moeda verificada na posição de referência — falsos positivos eliminados")
print("   • Fases em pixels são mais consistentes que em cm²")

print("\n📁 ARQUIVOS GERADOS:")
print(f"   ✓ CSV de dados   : {csv_path}")
print(f"   ✓ CSV expandido  : {csv_expandido_path}")
if caminho_mosaico:
    print(f"   ✓ Mosaico        : {caminho_mosaico}")
if caminho_grafico:
    print(f"   ✓ Gráfico análise: {caminho_grafico}")
if caminho_dist_g:
    print(f"   ✓ Gráfico dist. G: {caminho_dist_g}")

print("\n" + "="*80)
print("🎯 Processamento concluído com sucesso!")
print("="*80)

# ======================================================================
# TABELA RESUMO DETALHADA
# ======================================================================
print("\n📋 TABELA RESUMO DETALHADA:")
print("="*110)
print(f"{'Dia':<5} {'Imagem':<30} {'Pixels':<12} {'Área':<10} "
      f"{'Threshold':<11} {'Cresc.%':<10} {'Fase':<15}")
print("-"*110)
for idx_r, row in df_expandido.iterrows():
    emoji     = ('🌱' if row['Fase'] == 'inicial'
                 else ('🌿' if row['Fase'] == 'intermediario' else '🥬'))
    nome_curto = row['Imagem'][:28]
    print(f"{row['Dia']:<5} {nome_curto:<30} {row['Pixels_Alface']:<12,} "
          f"{row['Area_cm2']:<10.2f} {row['Threshold_G']:<11.0f} "
          f"{row['Crescimento_Diario_Pct']:<10.2f} {emoji} {row['Fase']:<15}")
print("="*110)

print("\n✨ Análise completa finalizada!")
print(f"📂 Todos os arquivos foram salvos em: {PASTA_SAIDA}")

# ======================================================================
# made by Antunes_Gustavo
# ======================================================================
