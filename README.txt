================================================================================
   ANÁLISE DE CRESCIMENTO DE ALFACE — SEGMENTAÇÃO POR CANAL G
   README — Guia de Uso
   made by Antunes_Gustavo
================================================================================

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  O QUE ESSE CÓDIGO FAZ?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Este script analisa fotografias diárias de uma alface e mede sua área foliar
automaticamente usando visão computacional. Ele segmenta (separa) a planta do
fundo usando apenas o canal de cor Verde (G) da imagem e usa uma moeda de
referência para converter pixels em centímetros quadrados reais.

No final, gera gráficos de crescimento, uma curva polinomial de ajuste,
arquivos CSV com os dados e um mosaico visual com todas as imagens.


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PRÉ-REQUISITOS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Você precisa ter o Python 3.8 ou superior instalado.
Instale as bibliotecas necessárias com o comando abaixo no terminal:

    pip install opencv-python numpy matplotlib pandas

Bibliotecas utilizadas:
  • opencv-python  → processamento de imagens
  • numpy          → operações matemáticas com arrays
  • matplotlib     → geração de gráficos
  • pandas         → manipulação de tabelas e exportação CSV


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  COMO PREPARAR SUAS IMAGENS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Fotografe a alface diariamente, sempre do mesmo ângulo e distância.

2. OBRIGATÓRIO: Coloque uma moeda (padrão: moeda de R$0,25 — diâmetro 2,7 cm)
   sempre no mesmo canto da imagem, visível em TODAS as fotos.
   Ela serve como referência de escala para calcular a área real em cm².

3. Organize todas as fotos em UMA única pasta.
   Formatos aceitos: .jpg  e  .png

4. As imagens serão ordenadas automaticamente pela DATA DE MODIFICAÇÃO
   do arquivo (da mais antiga para a mais recente).
   → Dica: se capturou as fotos com câmera/celular, a data de modificação
     normalmente já corresponde à data de captura. Se renomeou os arquivos,
     confira se a data de modificação ainda está correta.


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  CONFIGURAÇÃO — O QUE VOCÊ PRECISA EDITAR NO CÓDIGO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Abra o arquivo  alface_segmentacao_canal_g.py  e localize a seção
"⚙️ CONFIGURAÇÕES DO USUÁRIO — EDITE AQUI" logo no início do script.

Existem apenas 3 variáveis obrigatórias para alterar:


  FOLDER_PATH = './imagens'
  ┗━ Caminho para a pasta onde estão as suas fotos.
     Exemplos:
       Windows → FOLDER_PATH = 'C:/Users/Gustavo/Desktop/fotos_alface'
       Linux   → FOLDER_PATH = '/home/gustavo/fotos_alface'
       Relativo→ FOLDER_PATH = './imagens'   (pasta "imagens" na mesma
                                              pasta do script)


  PASTA_SAIDA = './resultados'
  ┗━ Caminho para a pasta onde os resultados serão salvos (CSVs, gráficos,
     mosaico). A pasta é criada automaticamente se não existir.
     Exemplos:
       Windows → PASTA_SAIDA = 'C:/Users/Gustavo/Desktop/resultados'
       Relativo→ PASTA_SAIDA = './resultados'


  DIAMETRO_MOEDA_CM = 2.7
  ┗━ Diâmetro real da moeda usada como referência, em centímetros.
     Valores comuns (moedas brasileiras):
       R$0,05 → 1,70 cm
       R$0,10 → 2,00 cm
       R$0,25 → 2,40 cm   ← conferir o seu exemplar
       R$0,50 → 2,35 cm
       R$1,00 → 2,70 cm   ← padrão atual do código
     Ajuste conforme a moeda que você usou no experimento.


Configurações opcionais (já vêm com valores padrão, altere se precisar):

  CRIAR_MOSAICO     = True   → False para não gerar o painel de miniaturas
  LARGURA_MINIATURA = 320    → largura de cada foto no mosaico (pixels)
  ALTURA_MINIATURA  = 240    → altura de cada foto no mosaico (pixels)
  COLUNAS_MOSAICO   = 5      → número de colunas no mosaico
  TOLERANCIA_POSICAO_MOEDA = 40
                             → distância máxima (em px) que a moeda pode
                               se deslocar entre fotos antes de ser
                               ignorada. Aumente se a câmera se mover muito.


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  COMO EXECUTAR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Após configurar as variáveis, abra o terminal na pasta do script e execute:

    python alface_segmentacao_canal_g.py

O script irá:
  1. Ler e ordenar todas as imagens da pasta
  2. Calibrar a escala usando a moeda na 1ª imagem
  3. Processar cada imagem com o pipeline de segmentação
  4. Exibir os gráficos do pipeline para cada imagem
  5. Exibir os gráficos de análise de crescimento
  6. Salvar todos os arquivos na PASTA_SAIDA


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ARQUIVOS GERADOS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Todos salvos na PASTA_SAIDA que você definiu:

  dados_alface_canal_G.csv
  ┗━ Tabela principal com, para cada imagem:
       Imagem | Pixels_Alface | Area_cm2 | Diametro_Equivalente_cm |
       Lado_Equivalente_cm | Threshold_G | Fase

  dados_alface_canal_G_expandido.csv
  ┗━ Mesmos dados acrescidos de métricas de crescimento:
       Dia | Crescimento_Absoluto_cm2 | Crescimento_Pixels |
       Crescimento_Acumulado_cm2 | Crescimento_Acumulado_px

  analise_completa_canal_G.png
  ┗━ Painel com 6 gráficos:
       1. Crescimento da área + curva polinomial de grau 3
       2. Pixels detectados por fase
       3. Taxa de crescimento diário (%)
       4. Evolução do threshold ao longo do tempo
       5. Correlação entre pixels e área em cm²
       6. Crescimento acumulado desde o início

  distribuicao_canal_G_por_fase.png
  ┗━ Histogramas da intensidade do canal G separados por fase de crescimento

  MOSAICO_CANAL_G.jpg
  ┗━ Painel visual com miniaturas de todas as imagens processadas,
     com a área medida sobreposta em cada uma


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  COMO FUNCIONA — RESUMO TÉCNICO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Segmentação (separar a alface do fundo):
  1. Extrai apenas o canal Verde (G) da imagem BGR
  2. Aplica suavização Gaussiana para reduzir ruído (kernel 5×5)
  3. Calcula o threshold automático com o método de Otsu
  4. Subtrai 15 do threshold (torna a detecção mais sensível ao verde)
  5. Gera máscara binária: pixels acima do threshold = alface (branco)
  6. Remove pequenos componentes espúrios (área < 150 px)
  7. Mantém apenas o maior componente conectado (a alface principal)
  8. Suaviza as bordas com operações morfológicas

Calibração de escala:
  • Na 1ª imagem, detecta círculos com a Transformada de Hough
  • Identifica a moeda pelo círculo com maior variância de Laplaciano
  • Calcula: pixels/cm = diâmetro em pixels / DIAMETRO_MOEDA_CM
  • Nas imagens seguintes, a moeda é buscada próxima à posição original
    (± TOLERANCIA_POSICAO_MOEDA px) para evitar falsos positivos

Fases de crescimento (baseado em pixels):
  🌱 Inicial       → menos de 300.000 pixels detectados
  🌿 Intermediária → entre 300.000 e 400.000 pixels
  🥬 Final         → mais de 400.000 pixels
  (uma vez atingida uma fase, não retrocede)

Modelo matemático:
  • Ajuste de polinômio de grau 3 (cúbico) sobre os dados de área
  • Coeficientes exibidos no terminal ao final da execução


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  POSSÍVEIS PROBLEMAS E SOLUÇÕES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PROBLEMA: "Moeda não detectada na calibração inicial!"
  → A moeda não foi encontrada na 1ª imagem. Verifique se ela está visível,
    bem iluminada e com contraste suficiente com o fundo.
  → Tente ajustar os parâmetros minRadius e maxRadius em HoughCircles
    conforme o tamanho aparente da moeda nas suas fotos.

PROBLEMA: Área detectada parece muito grande ou muito pequena
  → Confirme o valor de DIAMETRO_MOEDA_CM (em centímetros).
  → Verifique se a moeda e a alface estão no mesmo plano focal (mesma
    distância da câmera).

PROBLEMA: O script captura fundo junto com a alface
  → Tente aumentar o ajuste_threshold (ex: de -15 para -5 ou 0) na chamada
    de pipeline_canal_verde dentro do loop principal.
  → Certifique-se de que o fundo é suficientemente escuro / diferente da
    planta em termos do canal verde.

PROBLEMA: Imagens fora de ordem cronológica
  → O script ordena por data de modificação do arquivo. Se os arquivos foram
    copiados ou renomeados, a data pode ter mudado. Renomeie os arquivos em
    ordem alfabética/cronológica (ex: dia_01.jpg, dia_02.jpg, ...) para
    garantir a ordem correta.

PROBLEMA: "ModuleNotFoundError: No module named 'cv2'"
  → Execute:  pip install opencv-python


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ESTRUTURA DE ARQUIVOS DO PROJETO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  meu_projeto/
  │
  ├── alface_segmentacao_canal_g.py   ← script principal
  ├── README.txt                      ← este arquivo
  │
  ├── imagens/                        ← suas fotos (FOLDER_PATH)
  │   ├── dia_01.jpg
  │   ├── dia_02.jpg
  │   └── ...
  │
  └── resultados/                     ← gerado automaticamente (PASTA_SAIDA)
      ├── dados_alface_canal_G.csv
      ├── dados_alface_canal_G_expandido.csv
      ├── analise_completa_canal_G.png
      ├── distribuicao_canal_G_por_fase.png
      └── MOSAICO_CANAL_G.jpg


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  LICENÇA / CRÉDITOS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  made by Antunes_Gustavo

  Uso livre para fins acadêmicos e pesquisa.
  Ao utilizar ou modificar este código, mantenha os créditos do autor.

================================================================================
