import tkinter as tk
from tkinter import font
import cv2
from PIL import Image, ImageTk
import google.generativeai as genai
import os
from dotenv import load_dotenv
import threading
import time
import json

# --- ALTERAÇÃO AQUI (1): Nova importação ---
from inference_sdk import InferenceHTTPClient

CONFIDENCE_THRESHOLD = 0.50  # Ajustei a confiança para o novo modelo
COOLDOWN_SECONDS = 5

# Carrega as chaves de API
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

try:
    genai.configure(api_key=GEMINI_API_KEY)
    model_gemini = genai.GenerativeModel(model_name="models/gemini-pro-vision")
except Exception as e:
    print(f"Erro ao configurar a API do Gemini: {e}")
    exit()

# --- ALTERAÇÃO AQUI (2): Inicializando o novo cliente de inferência ---
try:
    CLIENT = InferenceHTTPClient(
        api_url="https://detect.roboflow.com", api_key=ROBOFLOW_API_KEY
    )
    print("Cliente de inferência do Roboflow conectado com sucesso.")
except Exception as e:
    print(f"Erro ao conectar com a API de inferência do Roboflow: {e}")
    exit()


class YoloGeminiApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Identificador com Roboflow Serverless API + Gemini")
        self.root.geometry("1200x600")

        self.last_analysis_time = 0
        self.analysis_in_progress = False

        # O restante da inicialização da interface é idêntico...
        main_frame = tk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        video_frame = tk.Frame(main_frame, bd=2, relief=tk.SUNKEN)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.video_label = tk.Label(video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        info_frame = tk.Frame(main_frame, width=350, padx=10)
        info_frame.pack(side=tk.RIGHT, fill=tk.Y)
        info_frame.pack_propagate(False)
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
            text="Aguardando ferramenta...",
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
        self.cap = cv2.VideoCapture(0)
        self.update_frame()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(15, self.update_frame)
            return

        frame = cv2.flip(frame, 1)

        # --- ALTERAÇÃO AQUI (3): Lógica de predição e leitura dos resultados ---
        object_detected = False
        if not self.analysis_in_progress:
            try:
                # A predição agora é feita com o método .infer()
                results = CLIENT.infer(
                    frame, model_id="tets-tools/2", confidence=CONFIDENCE_THRESHOLD
                )

                for prediction in results["predictions"]:
                    object_detected = True

                    x = prediction["x"]
                    y = prediction["y"]
                    width = prediction["width"]
                    height = prediction["height"]

                    x1 = int(x - width / 2)
                    y1 = int(y - height / 2)
                    x2 = int(x + width / 2)
                    y2 = int(y + height / 2)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    current_time = time.time()
                    if current_time - self.last_analysis_time > COOLDOWN_SECONDS:
                        self.analysis_in_progress = True
                        self.update_info_labels(
                            "Analisando ferramenta detectada...", ""
                        )
                        cropped_image = frame[y1:y2, x1:x2]
                        thread = threading.Thread(
                            target=self.analyze_with_gemini,
                            args=(cropped_image,),
                            daemon=True,
                        )
                        thread.start()
                        break
            except Exception as e:
                # Ignora erros de inferência (ex: nenhum objeto detectado) para não parar o vídeo
                pass

        if not object_detected and not self.analysis_in_progress:
            self.update_info_labels("Aguardando ferramenta...", "")

        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(cv2image)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(30, self.update_frame)

    # NENHUMA ALTERAÇÃO NECESSÁRIA DAQUI PARA BAIXO
    def analyze_with_gemini(self, cropped_image):
        try:
            pil_image = Image.fromarray(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))
            prompt = """
            Analise esta imagem de uma ferramenta de construção e identifique-a.
            Responda APENAS com um objeto JSON com a estrutura:
            {"objeto_nome": "Nome da ferramenta (ex: Martelo, Furadeira)", "material_principal": "Material principal (ex: Aço, Plástico/Metal)"}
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
