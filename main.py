import cv2
import threading
import time
from rich.console import Console
from rich.prompt import Prompt
from rich.panel import Panel

from vision_engine import get_faces_data
from memory_faces import add_to_memory, predict, get_nb_faces

console = Console()

current_frame = None
ai_locations = []
ai_names = []
ai_encodings = []

# Nouveaux verrous de sécurité
frame_lock = threading.Lock()
db_lock = threading.Lock() 

class CameraStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # NOUVEAU : On force matériellement la caméra à filmer à 15 FPS
        # (L'œil humain perçoit la fluidité à partir de 12-15 FPS, c'est largement suffisant)
        self.stream.set(cv2.CAP_PROP_FPS, 15)
        
        self.ret, self.frame = self.stream.read()
        self.stopped = False
# ... (le reste de la classe ne change pas)

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            self.ret, self.frame = self.stream.read()

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

def ai_worker():
    global current_frame, ai_locations, ai_names, ai_encodings
    while True:
        with frame_lock:
            frame_to_process = current_frame.copy() if current_frame is not None else None

        if frame_to_process is not None:
            locations, encodings = get_faces_data(frame_to_process)
            
            names = []
            for enc in encodings:
                # Le feu tricolore : on attend que la base soit libre pour lire
                with db_lock:
                    names.append(predict(enc))
            
            with frame_lock:
                ai_locations = locations
                ai_encodings = encodings
                ai_names = names
        
        time.sleep(0.3) 

def main():
    video_capture = CameraStream(0).start()
    time.sleep(1.0)
    
    if not video_capture.ret:
        console.print("[bold red]Erreur : Impossible d'acceder a la camera.[/bold red]")
        return

    threading.Thread(target=ai_worker, daemon=True).start()

    console.clear()
    console.print(Panel.fit("[bold blue]Vision Engine - Reconnaissance Faciale[/bold blue]\n- Appuie sur 'Espace' pour corriger un nom.\n- Appuie sur 'q' pour quitter."))

    global current_frame, ai_locations, ai_names, ai_encodings

    while True:
        ret, frame = video_capture.read()
        if not ret or frame is None:
            continue

        with frame_lock:
            current_frame = frame.copy()
            display_locations = list(ai_locations)
            display_names = list(ai_names)
            display_encodings = list(ai_encodings)

        for (top, right, bottom, left), nom in zip(display_locations, display_names):
            couleur = (0, 0, 255) if nom == "Inconnu" else (0, 255, 0)
            cv2.rectangle(frame, (left, top), (right, bottom), couleur, 2)
            cv2.putText(frame, nom, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, couleur, 2)

        cv2.imshow('Camera En Direct', frame)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
            
        elif key == 32:  
            if not display_locations:
                console.print("[yellow]Aucun visage detecte a corriger.[/yellow]")
                continue
                
            frame_pause = frame.copy()
            for i, (top, right, bottom, left) in enumerate(display_locations):
                cv2.putText(frame_pause, f"ID: {i}", (left, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2)
            
            cv2.imshow('Camera En Direct', frame_pause)
            cv2.waitKey(1) 
            
            console.print(f"\n[cyan]--- Mode Apprentissage ({get_nb_faces()} visages en memoire) ---[/cyan]")
            
            if len(display_locations) > 1:
                choix_id = Prompt.ask(f"Quel ID veux-tu corriger ? (0 a {len(display_locations)-1})")
            else:
                choix_id = "0"
                
            if choix_id.isdigit() and 0 <= int(choix_id) < len(display_locations):
                index = int(choix_id)
                
                # Desactivation de l'affichage pour eviter le plantage Wayland
                cv2.destroyWindow('Camera En Direct')
                
                vrai_nom = Prompt.ask(f"Entrez le nom pour le visage ID {index}")
                
                if vrai_nom.strip():
                    # Le feu tricolore : on s'assure que le Cerveau ne lit pas pendant qu'on ecrit
                    with db_lock:
                        if add_to_memory(display_encodings[index], vrai_nom.capitalize()):
                            console.print(f"[green]Succes. Le profil de {vrai_nom.capitalize()} a ete ajoute/renforce.[/green]")
            
            console.print("[dim]Reprise du flux video...[/dim]")

    video_capture.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()