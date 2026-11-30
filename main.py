from pathlib import Path
from datetime import datetime
import time
import traceback

import cv2
import numpy as np

from gpiozero import MotionSensor, LED
from picamera2 import Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics


# =====================================================
# 1. ESTRUTURA DE DIRETORIOS
# =====================================================

PASTA_PROJETO = Path(__file__).resolve().parent

PASTA_CAPTURA = PASTA_PROJETO / "capturas_ai"
PASTA_PROCESSADAS = PASTA_PROJETO / "capturas_processadas"

PASTA_CAPTURA.mkdir(parents=True, exist_ok=True)
PASTA_PROCESSADAS.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. CONFIGURACOES GERAIS
# =====================================================

# Pinos GPIO - numeracao BCM
PINO_PIR = 17
PINO_LED = 27

# Modelo YOLOv8n personalizado, quantizado e empacotado para o IMX500
CAMINHO_MODELO = (
    Path.home()
    / "models"
    / "saorockets"
    / "output"
    / "network.rpk"
)

# Classes do modelo personalizado (IDs 0, 1 e 2)
CAMINHO_LABELS = (
    Path.home()
    / "models"
    / "saorockets"
    / "output"
    / "labels.txt"
)

# Resolucao da fotografia
LARGURA_CAMERA = 1920
ALTURA_CAMERA = 1080

# Qualidade JPEG (0 a 100)
QUALIDADE_JPEG = 90

# Confianca minima das deteccoes
CONFIANCA_MINIMA = 0.40

# Tempo para estabilizacao do PIR
TEMPO_ESTABILIZACAO_PIR = 15

# Tentativas para obter uma inferencia valida
MAX_TENTATIVAS = 30

# Titulo da janela de visualizacao
TITULO_JANELA = "Sao Rockets - Resultado da IA"

# Configurações da janela de visualização
LARGURA_EXIBICAO = 1000
TEMPO_EXIBICAO = 10


# =====================================================
# 3. INICIALIZACAO DO MODELO IMX500
# =====================================================

def inicializar_modelo():

    print("\n[IMX500] Inicializando modelo YOLOv8n personalizado...")

    # Verifica se o modelo existe.

    if not CAMINHO_MODELO.is_file():

        raise FileNotFoundError(
            f"Modelo RPK nao encontrado: {CAMINHO_MODELO}"
        )

    # Verifica se o arquivo de classes existe.

    if not CAMINHO_LABELS.is_file():

        raise FileNotFoundError(
            f"Arquivo de classes nao encontrado: {CAMINHO_LABELS}"
        )

    # Carrega as classes personalizadas do Sao Rockets.

    labels = CAMINHO_LABELS.read_text(
        encoding="utf-8"
    ).splitlines()

    # Carrega a rede neural na AI Camera.
    # Deve acontecer antes de criar o objeto Picamera2.

    imx500 = IMX500(str(CAMINHO_MODELO))

    intrinsics = imx500.network_intrinsics

    # Configura os parametros da rede.

    if intrinsics is None:

        intrinsics = NetworkIntrinsics()

        intrinsics.task = "object detection"

    elif intrinsics.task != "object detection":

        raise RuntimeError(
            "O modelo carregado nao e de deteccao de objetos."
        )

    # Configuracoes equivalentes ao teste oficial:
    # --bbox-normalization
    # --bbox-order xy

    intrinsics.bbox_normalization = True
    intrinsics.bbox_order = "xy"

    # Configura os nomes das classes.

    intrinsics.labels = labels

    # Completa configuracoes padrao da rede.

    intrinsics.update_with_defaults()

    print("[OK] Modelo carregado na AI Camera.")

    print(f"[IMX500] Total de rotulos: {len(labels)}")

    print("[IMX500] Classes personalizadas configuradas.")

    return imx500, intrinsics


# =====================================================
# 4. INICIALIZACAO DA CAMERA
# =====================================================

def inicializar_camera(imx500, intrinsics):

    print("\n[CAMERA] Inicializando Raspberry Pi AI Camera...")

    # Cria a camera correspondente ao IMX500.

    picam2 = Picamera2(imx500.camera_num)

    # Configura o fluxo interno de imagens.
    # Nao abre janela de visualizacao.

    configuracao = picam2.create_preview_configuration(

        main={
            "format": "RGB888",
            "size": (
                LARGURA_CAMERA,
                ALTURA_CAMERA
            )
        },

        controls={
            "FrameRate": intrinsics.inference_rate
        },

        buffer_count=12
    )

    try:

        # Exibe o progresso de carregamento do firmware.

        imx500.show_network_fw_progress_bar()

        # Inicia a camera sem mostrar video.

        picam2.start(
            configuracao,
            show_preview=False
        )

        # Ajusta o enquadramento caso o modelo exija
        # preservacao da proporcao da imagem.

        if intrinsics.preserve_aspect_ratio:

            imx500.set_auto_aspect_ratio()

        print("[OK] AI Camera inicializada.")

        return picam2

    except Exception:

        picam2.close()

        raise


# =====================================================
# 5. EXTRACAO DOS RESULTADOS DA IA
# =====================================================

def extrair_deteccoes(
    imx500,
    intrinsics,
    picam2,
    metadata
):

    # Recupera os resultados produzidos pelo IMX500.

    resultados = imx500.get_outputs(
        metadata,
        add_batch=True
    )

    # Se a inferencia ainda nao estiver disponivel,
    # retorna None para permitir uma nova tentativa.

    if resultados is None:

        return None

    # O YOLO11n retorna tres saidas:
    # 0 - Bounding boxes
    # 1 - Confiancas
    # 2 - Classes identificadas

    if len(resultados) < 3:

        raise RuntimeError(
            "Formato inesperado dos resultados do YOLO."
        )

    caixas = np.asarray(resultados[0][0])

    confiancas = np.asarray(
        resultados[1][0]
    ).reshape(-1)

    classes = np.asarray(
        resultados[2][0]
    ).reshape(-1)

    # Converte coordenadas normalizadas.

    if intrinsics.bbox_normalization:

        input_width, input_height = imx500.get_input_size()

        caixas = caixas / input_height

    # Ajusta a ordem das coordenadas.
    # O modelo utiliza xy:
    # x_min, y_min, x_max, y_max.

    if intrinsics.bbox_order == "xy":

        caixas = caixas[:, [1, 0, 3, 2]]

    deteccoes = []

    # Percorre os objetos identificados.

    for caixa, confianca, class_id in zip(
        caixas,
        confiancas,
        classes
    ):

        confianca = float(confianca)

        # Ignora deteccoes com confianca insuficiente.

        if confianca < CONFIANCA_MINIMA:

            continue

        class_id = int(class_id)

        # Recupera o nome da classe.

        if 0 <= class_id < len(intrinsics.labels):

            nome_classe = intrinsics.labels[class_id]

        else:

            nome_classe = f"classe_{class_id}"

        # Converte as coordenadas da rede neural
        # para as coordenadas da imagem capturada.

        retangulo = imx500.convert_inference_coords(
            caixa,
            metadata,
            picam2
        )

        # Compatibilidade com diferentes versoes do Picamera2.
        # Algumas retornam um objeto com atributos.
        # Outras retornam uma tupla:
        # (x, y, largura, altura).

        if hasattr(retangulo, "x"):

            x = retangulo.x
            y = retangulo.y
            largura = retangulo.width
            altura = retangulo.height

        else:

            if not isinstance(
                retangulo,
                (tuple, list, np.ndarray)
            ) or len(retangulo) != 4:

                raise RuntimeError(
                    "Formato inesperado das coordenadas: "
                    f"{retangulo}"
                )

            x, y, largura, altura = retangulo

        # Garante que os valores sejam inteiros.

        x = int(x)
        y = int(y)
        largura = int(largura)
        altura = int(altura)

        # Armazena os resultados.

        deteccoes.append({

            "classe": nome_classe,

            "classe_id": class_id,

            "confianca": confianca,

            "caixa": (
                x,
                y,
                largura,
                altura
            )

        })

    return deteccoes


# =====================================================
# 6. CAPTURA DA FOTOGRAFIA COM INFERENCIA
# =====================================================

def capturar_imagem(imx500, intrinsics, picam2):

    print("\n[CAMERA] Capturando fotografia...")

    inicio = time.monotonic()

    for tentativa in range(MAX_TENTATIVAS):

        # Captura uma requisicao da camera.
        # Ela contem a imagem e os metadados
        # correspondentes ao mesmo quadro.

        request = picam2.capture_request()

        try:

            metadata = request.get_metadata()

            if not metadata:

                continue

            # Extrai os resultados da IA associados
            # ao quadro capturado.

            deteccoes = extrair_deteccoes(
                imx500,
                intrinsics,
                picam2,
                metadata
            )

            # Aguarda uma inferencia valida.

            if deteccoes is None:

                continue

            # Copia a imagem antes de liberar a requisicao.

            imagem = request.make_array("main").copy()

            duracao = time.monotonic() - inicio

            print("[OK] Fotografia capturada.")

            print(
                f"[IMX500] Inferencia recebida em {duracao:.2f}s."
            )

            return imagem, deteccoes, duracao

        finally:

            # Libera o buffer da camera.

            request.release()

    raise TimeoutError(
        "Nao foi possivel obter uma inferencia valida "
        f"apos {MAX_TENTATIVAS} tentativas."
    )


# =====================================================
# 7. DESENHO DAS IDENTIFICACOES
# =====================================================

def desenhar_deteccoes(imagem, deteccoes):

    imagem_processada = imagem.copy()

    altura_imagem, largura_imagem = imagem_processada.shape[:2]

    for deteccao in deteccoes:

        x, y, largura, altura = deteccao["caixa"]

        # Limita as coordenadas aos limites da imagem.

        x1 = max(0, min(x, largura_imagem - 1))
        y1 = max(0, min(y, altura_imagem - 1))

        x2 = max(
            0,
            min(x + largura, largura_imagem - 1)
        )

        y2 = max(
            0,
            min(y + altura, altura_imagem - 1)
        )

        nome = deteccao["classe"]

        confianca = deteccao["confianca"]

        texto = f"{nome} {confianca:.0%}"

        # Desenha a bounding box.

        cv2.rectangle(
            imagem_processada,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Desenha o nome do objeto e sua confianca.

        cv2.putText(
            imagem_processada,
            texto,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    return imagem_processada


# =====================================================
# 8. EXIBICAO DA IMAGEM PROCESSADA
# =====================================================

def exibir_imagem(imagem):

    print("\n[VISUALIZACAO] Preparando imagem...")

    try:

        # Recupera as dimensoes originais.

        altura_original, largura_original = imagem.shape[:2]

        # Calcula a escala para obter 1000 pixels horizontais,
        # preservando a proporcao da fotografia.

        escala = LARGURA_EXIBICAO / largura_original

        nova_altura = round(altura_original * escala)

        # Redimensiona somente a imagem exibida.
        # A fotografia original permanece intacta.

        imagem_exibicao = cv2.resize(
            imagem,
            (LARGURA_EXIBICAO, nova_altura),
            interpolation=cv2.INTER_AREA
        )

        print(
            f"[VISUALIZACAO] Resolucao: "
            f"{LARGURA_EXIBICAO}x{nova_altura}px"
        )

        # Cria a janela ajustada ao tamanho da imagem.

        cv2.namedWindow(
            TITULO_JANELA,
            cv2.WINDOW_AUTOSIZE
        )

        cv2.imshow(
            TITULO_JANELA,
            imagem_exibicao
        )

        print(
            f"[VISUALIZACAO] Janela aberta por "
            f"{TEMPO_EXIBICAO} segundos."
        )

        print(
            "[VISUALIZACAO] Pressione Q ou ESC "
            "para fechar antecipadamente."
        )

        # Define o prazo de encerramento.

        prazo = time.monotonic() + TEMPO_EXIBICAO

        while time.monotonic() < prazo:

            # Atualiza os eventos da janela.

            tecla = cv2.waitKey(50) & 0xFF

            # Permite fechar antecipadamente pelo teclado.

            if tecla in (ord("q"), 27):

                break

            # Verifica se a janela foi fechada pelo botao X.

            try:

                visivel = cv2.getWindowProperty(
                    TITULO_JANELA,
                    cv2.WND_PROP_VISIBLE
                )

                if visivel < 1:

                    break

            except cv2.error:

                break

        print("[VISUALIZACAO] Encerrando janela.")

    except cv2.error as erro:

        print("[AVISO] Nao foi possivel abrir a janela grafica.")

        print(f"Detalhes: {erro}")

    finally:

        # Fecha a janela e libera os recursos graficos.

        cv2.destroyAllWindows()

        cv2.waitKey(1)

        print("[VISUALIZACAO] Janela fechada.")


# =====================================================
# 9. SALVAMENTO DAS FOTOGRAFIAS
# =====================================================

def salvar_imagens(
    imagem_original,
    deteccoes,
    arquivo_original,
    arquivo_processado
):

    # Salva a fotografia sem identificacoes.

    sucesso_original = cv2.imwrite(

        str(arquivo_original),

        imagem_original,

        [
            cv2.IMWRITE_JPEG_QUALITY,
            QUALIDADE_JPEG
        ]
    )

    if not sucesso_original:

        raise RuntimeError(
            "Falha ao salvar a fotografia original."
        )

    # Cria uma imagem com as identificacoes.

    imagem_anotada = desenhar_deteccoes(
        imagem_original,
        deteccoes
    )

    # Salva a fotografia processada.

    sucesso_processado = cv2.imwrite(

        str(arquivo_processado),

        imagem_anotada,

        [
            cv2.IMWRITE_JPEG_QUALITY,
            QUALIDADE_JPEG
        ]
    )

    if not sucesso_processado:

        raise RuntimeError(
            "Falha ao salvar a fotografia processada."
        )

    print("\n[ARQUIVOS] Fotografias armazenadas.")

    print(f"[ORIGINAL] {arquivo_original}")

    print(f"[PROCESSADA] {arquivo_processado}")

    return imagem_anotada


# =====================================================
# 10. PROCESSAMENTO DO EVENTO
# =====================================================

def processar_evento(imx500, intrinsics, picam2):

    timestamp = datetime.now()

    identificador = timestamp.strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    # Define os caminhos dos arquivos.

    arquivo_original = (
        PASTA_CAPTURA /
        f"captura_{identificador}.jpg"
    )

    arquivo_processado = (
        PASTA_PROCESSADAS /
        f"proc_{identificador}.jpg"
    )

    # Captura a fotografia e os resultados da IA.

    imagem, deteccoes, duracao = capturar_imagem(
        imx500,
        intrinsics,
        picam2
    )

    # Salva as imagens e recupera a imagem anotada.

    imagem_anotada = salvar_imagens(
        imagem,
        deteccoes,
        arquivo_original,
        arquivo_processado
    )

    # Exibe os resultados no terminal.

    print("\n========== RESULTADO DA IA ==========")

    if not deteccoes:

        print("Nenhum objeto identificado.")

    else:

        for deteccao in deteccoes:

            print(
                f"Objeto: {deteccao['classe']} | "
                f"Confianca: "
                f"{deteccao['confianca'] * 100:.1f}%"
            )

    print("\n=====================================")

    print(f"Total de deteccoes: {len(deteccoes)}")

    print(
        f"Tempo para obter fotografia e inferencia: "
        f"{duracao:.2f}s"
    )

    # Exibe a imagem processada depois de salvar os arquivos.
    # O monitoramento fica pausado enquanto a janela estiver aberta.

    exibir_imagem(imagem_anotada)

    return len(deteccoes)


# =====================================================
# 11. MONITORAMENTO PRINCIPAL
# =====================================================

def main():

    PIR = None

    LED_INDICADOR = None

    PICAM2 = None

    try:

        print("\n======================================")
        print("       SAO ROCKETS - AI CAMERA")
        print("======================================")

        # ---------------------------------------------
        # FASE 1: INICIALIZAR HARDWARE
        # ---------------------------------------------

        print("\n[HARDWARE] Inicializando sensores...")

        PIR = MotionSensor(PINO_PIR)

        LED_INDICADOR = LED(PINO_LED)

        LED_INDICADOR.off()

        print("[OK] Sensor PIR inicializado.")

        print("[OK] LED indicador inicializado.")

        # ---------------------------------------------
        # FASE 2: INICIALIZAR INTELIGENCIA ARTIFICIAL
        # ---------------------------------------------

        imx500, intrinsics = inicializar_modelo()

        # ---------------------------------------------
        # FASE 3: INICIALIZAR CAMERA
        # ---------------------------------------------

        PICAM2 = inicializar_camera(
            imx500,
            intrinsics
        )

        # ---------------------------------------------
        # FASE 4: ESTABILIZAR SENSOR PIR
        # ---------------------------------------------

        print(
            f"\n[STANDBY] Estabilizando PIR "
            f"({TEMPO_ESTABILIZACAO_PIR}s)..."
        )

        time.sleep(TEMPO_ESTABILIZACAO_PIR)

        print("\n[OK] Sistema pronto.")

        print("[MONITORAMENTO] Aguardando movimento.")

        print("Pressione Ctrl+C para encerrar.\n")

        # ---------------------------------------------
        # FASE 5: LOOP PRINCIPAL
        # ---------------------------------------------

        while True:

            print("[STANDBY] Aguardando presenca...")

            # Aguarda a deteccao de movimento.

            PIR.wait_for_motion()

            horario = datetime.now().strftime("%H:%M:%S")

            print(f"\n[{horario}] Movimento detectado!")

            # -----------------------------------------
            # FASE 6: ACENDER LED
            # -----------------------------------------

            LED_INDICADOR.on()

            print("[LED] LED aceso.")

            # -----------------------------------------
            # FASE 7: CAPTURAR E PROCESSAR FOTOGRAFIA
            # -----------------------------------------

            try:

                quantidade = processar_evento(
                    imx500,
                    intrinsics,
                    PICAM2
                )

                print(
                    f"\n[CONCLUIDO] "
                    f"{quantidade} deteccoes registradas."
                )

            except Exception as erro:

                print(
                    f"\n[ERRO] Falha durante o evento: {erro}"
                )

                traceback.print_exc()

            # -----------------------------------------
            # FASE 8: AGUARDAR FIM DO MOVIMENTO
            # -----------------------------------------

            print("\n[STANDBY] Aguardando sensor desarmar...")

            print(
                "[LED] LED permanecera aceso "
                "enquanto houver movimento."
            )

            PIR.wait_for_no_motion()

            # -----------------------------------------
            # FASE 9: APAGAR LED
            # -----------------------------------------

            LED_INDICADOR.off()

            horario = datetime.now().strftime("%H:%M:%S")

            print(f"\n[{horario}] Area livre.")

            print("[LED] LED apagado.")

            print(
                "[STANDBY] Retornando ao modo de espera.\n"
            )

    except KeyboardInterrupt:

        print("\n[ENCERRAMENTO] Interrompido pelo usuario.")

    except Exception as erro:

        print(f"\n[ERRO FATAL] {erro}")

        traceback.print_exc()

    finally:

        # ---------------------------------------------
        # LIBERACAO DOS RECURSOS
        # ---------------------------------------------

        if LED_INDICADOR is not None:

            LED_INDICADOR.off()

            LED_INDICADOR.close()

        if PIR is not None:

            PIR.close()

        if PICAM2 is not None:

            try:

                PICAM2.stop()

            except Exception:

                pass

            PICAM2.close()

        print("\n======================================")
        print("LED desligado.")
        print("Sensor PIR liberado.")
        print("AI Camera encerrada.")
        print("Sistema finalizado.")
        print("======================================")


# =====================================================
# 12. EXECUCAO
# =====================================================

if __name__ == "__main__":

    main()
