import face_recognition
import numpy as np
import cv2

def get_faces_data(frame):
    # Reduction avec INTER_NEAREST (rapide)
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    
    # Version Couleur (pour l'encodage)
    rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])
    
    # Version Noir & Blanc (pour la detection ultra rapide)
    gray_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    
    # RETOUR A LA NORMALE : On retire le blocage de l'upsample. 
    # L'algorithme zoome à nouveau par défaut (x1) pour trouver les visages éloignés.
    face_locations = face_recognition.face_locations(gray_small_frame, model="hog")
    
    # Encodage sur la version Couleur
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
    
    # Remise a l'echelle pour l'affichage
    scaled_locations = []
    for (top, right, bottom, left) in face_locations:
        scaled_locations.append((top * 4, right * 4, bottom * 4, left * 4))
        
    return scaled_locations, face_encodings