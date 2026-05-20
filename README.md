# Vision Engine - Reconnaissance Faciale En Direct

Vision Engine est un système de reconnaissance faciale en temps réel développé en Python. Cette implémentation est spécifiquement optimisée pour tourner de manière fluide sur des configurations matérielles modestes (ordinateurs portables sans GPU dédié) et pour s'exécuter correctement au sein d'environnements basés sur Wayland, tels que Fedora avec le compositeur Hyprland.

## Fonctionnalités

* **Flux vidéo fluide** : Capture vidéo découplée du traitement algorithmique grâce à une architecture multithread avancée.
* **Reconnaissance et détection optimisées** : Traitement de la détection faciale sur flux réduit et en niveaux de gris pour minimiser la charge CPU.
* **Base de données de visages** : Stockage persistant des signatures faciales (embeddings à 128 dimensions) avec ChromaDB.
* **Mode Apprentissage interactif** : Possibilité d'enregistrer de nouveaux visages ou de corriger des noms à la volée directement depuis le terminal via l'interface Rich.
* **Sécurisation mémoire** : Utilisation de verrous (Mutex) pour empêcher les accès concurrents à la base de données locale.

## Prérequis Système (Exemple pour Fedora)

Avant d'installer les dépendances Python, votre système doit disposer des outils de compilation requis pour assembler le moteur C++ subadjacent (dlib).

```bash
sudo dnf install python3.12-devel cmake gcc gcc-c++

```

## Installation

1. **Cloner le projet** et se positionner dans le répertoire de travail :
```bash
cd /chemin/vers/le/projet/facial_rec

```


2. **Créer un environnement virtuel sain** (Python 3.12 recommandé pour la stabilité des dépendances d'IA) :
```bash
python3.12 -m venv venv
source venv/bin/activate

```


3. **Installer les dépendances** via le fichier requirements.txt :
```bash
pip install -r requirements.txt

```



## Utilisation

Pour lancer l'application sur un système utilisant le protocole d'affichage Wayland, il est indispensable de forcer l'utilisation de la couche de compatibilité XWayland pour éviter les blocages de l'interface graphique OpenCV.

Exécutez la commande suivante :

```bash
QT_QPA_PLATFORM=xcb python main.py

```

### Commandes de l'interface

* **Barre Espace** : Met le flux en pause et ouvre le mode Apprentissage. La fenêtre vidéo se masque temporairement pour céder le focus au terminal. Entrez l'ID du visage affiché à l'écran puis saisissez le nom associé. Le flux reprend automatiquement dès la validation.
* **Touche q** : Quitte proprement l'application et libère les ressources matérielles (webcam et fenêtres graphiques).

## Architecture Technique

Pour garantir des performances stables sur un ordinateur portable standard, le projet repose sur une séparation stricte des tâches en trois fils d'exécution simultanés :

1. **La Capture (Yeux)** : Un thread dédié interroge la webcam en continu à une résolution matérielle fixée à 640x480 pour vider le tampon d'OpenCV et éviter l'accumulation de retard (buffer bloat).
2. **L'Affichage (Interface)** : La boucle principale rafraîchit la fenêtre graphique à la vitesse maximale de la caméra en dessinant les encadrés à partir des dernières coordonnées connues en mémoire vive.
3. **Le Traitement (Cerveau)** : Un thread d'arrière-plan s'exécute de façon asynchrone toutes les 300 millisecondes. Il réduit l'image à 25% de sa taille, la convertit en noir et blanc pour accélérer la détection de formes, calcule la signature de 128 dimensions, interroge ChromaDB puis met à jour la mémoire partagée.
"""