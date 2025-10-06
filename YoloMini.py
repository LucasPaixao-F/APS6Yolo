import tkinter as tk
from tkinter import font
import cv2
from PIL import Image, ImageTk
import google.generativeai as genai
import os
from dotenv import load_dotenv
import threading
from ultralytics import YOLO
import time
import json

CONFIDENCE_THRESHOLD = 0.65
COOLDOWN_SECONDS = 5

# Carrega a API Key do Gemini
load_dotenv()
try:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model_gemini = genai.GenerativeModel(model_name="gemini-2.0-flash")
except Exception as e:
    print(f"Erro ao configurar a API do Gemini: {e}")
    exit()

try:
    model_yolo = YOLO("yolov8n.pt")
except Exception as e:
    print(f"Erro ao carregar o modelo YOLO: {e}")
    print("Verifique sua conexão com a internet para o download do modelo.")
    exit()


class YoloGeminiApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Identificador Híbrido com YOLO + Gemini")
        self.root.geometry("1200x600")

        # Controle de estado para evitar análises repetidas
        self.last_analysis_time = 0
        self.analysis_in_progress = False

        # --- Frames Principais ---
        main_frame = tk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        video_frame = tk.Frame(main_frame, bd=2, relief=tk.SUNKEN)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.video_label = tk.Label(video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        info_frame = tk.Frame(main_frame, width=350, padx=10)
        info_frame.pack(side=tk.RIGHT, fill=tk.Y)
        info_frame.pack_propagate(False)

        # --- Widgets de Informação ---
        title_font = font.Font(family="Helvetica", size=14, weight="bold")
        label_font = font.Font(family="Helvetica", size=11, weight="bold")
        info_font = font.Font(family="Helvetica", size=11)

        tk.Label(info_frame, text="Análise do Objeto", font=title_font).pack(
            pady=(0, 20)
        )
        tk.Label(info_frame, text="Nome do Objeto:", font=label_font, anchor="w").pack(
            fill="x"
        )
        self.object_name_label = tk.Label(
            info_frame,
            text="Aguardando objeto...",
            font=info_font,
            anchor="w",
            wraplength=330,
            justify=tk.LEFT,
        )
        self.object_name_label.pack(fill="x", pady=(0, 15))
        tk.Label(
            info_frame, text="Material Principal:", font=label_font, anchor="w"
        ).pack(fill="x")
        self.material_type_label = tk.Label(
            info_frame,
            text="",
            font=info_font,
            anchor="w",
            wraplength=330,
            justify=tk.LEFT,
        )
        self.material_type_label.pack(fill="x", pady=(0, 15))

        # --- Inicialização ---
        self.cap = cv2.VideoCapture(0)
        self.update_frame()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(15, self.update_frame)
            return

        frame = cv2.flip(frame, 1)

        # --- DETECÇÃO COM YOLO ---
        results = model_yolo(frame, stream=True, verbose=False)

        object_detected = False
        for result in results:
            boxes = result.boxes
            for box in boxes:
                confidence = box.conf[0]
                # Se a confiança for alta e não houver análise em andamento
                if confidence > CONFIDENCE_THRESHOLD and not self.analysis_in_progress:
                    object_detected = True
                    # Pega as coordenadas do retângulo
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Desenha o retângulo na imagem
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Verifica o tempo de cooldown antes de iniciar uma nova análise
                    current_time = time.time()
                    if current_time - self.last_analysis_time > COOLDOWN_SECONDS:
                        self.analysis_in_progress = True
                        self.update_info_labels("Analisando objeto detectado...", "")

                        # Recorta o objeto da imagem original para enviar ao Gemini
                        cropped_image = frame[y1:y2, x1:x2]

                        # Inicia a análise do Gemini em uma thread
                        thread = threading.Thread(
                            target=self.analyze_with_gemini,
                            args=(cropped_image,),
                            daemon=True,
                        )
                        thread.start()

        if not object_detected and not self.analysis_in_progress:
            self.update_info_labels("Aguardando objeto...", "")

        # Converte o frame para exibição no Tkinter
        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(cv2image)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(15, self.update_frame)

    def analyze_with_gemini(self, cropped_image):
        try:
            # Converte a imagem recortada para o formato que o Gemini aceita
            pil_image = Image.fromarray(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))

            prompt = """
            Analise esta imagem recortada de um objeto e identifique-o como um material de construção.
            Responda APENAS com um objeto JSON com a estrutura:
            {"objeto_nome": "Nome do objeto", "material_principal": "Material principal"}
            Se não for um material de construção, retorne "Não é material de construção" em ambos os campos.
            """

            response = model_gemini.generate_content([prompt, pil_image])
            json_text = response.text.strip().replace("```json", "").replace("```", "")
            data = json.loads(json_text)

            self.root.after(
                0,
                self.update_info_labels,
                data.get("objeto_nome", "Erro"),
                data.get("material_principal", "Erro"),
            )

        except Exception as e:
            print(f"Erro na análise do Gemini: {e}")
            self.root.after(0, self.update_info_labels, "Erro na análise", "")
        finally:
            # Reseta o estado para permitir novas análises
            self.last_analysis_time = time.time()
            self.analysis_in_progress = False

    def update_info_labels(self, name, material):
        self.object_name_label.config(text=name)
        self.material_type_label.config(text=material)

    def on_closing(self):
        print("Fechando aplicação...")
        self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = YoloGeminiApp(root)
    root.mainloop()
