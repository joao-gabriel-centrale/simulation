École Centrale de Lille  
**Électif d'Integration - Conception d'un Cobot**

> *Ego sum via, veritas et vita.*

# Simulateur Delta et manipulation autonome

Application de simulation locale d'un robot Delta à trois degrés de liberté. Le serveur Flask conserve l'état du robot et des disques; le navigateur visualise et modifie l'environnement, tandis que le superviseur et le processus de vision restent indépendants.

## Installation et lancement

Dans un terminal à la racine du dépôt :

```powershell
python -m pip install -r requirements.txt
python app.py
```

Ouvrir ensuite `http://127.0.0.1:5000/`. Démarrer la publication vidéo dans l'interface, puis lancer le nœud vision dans un terminal séparé :

```powershell
python vision_node.py --url http://127.0.0.1:5000/video_feed
```

Le nœud vision ouvre une fenêtre OpenCV; `q` la ferme. Au premier lancement, il télécharge le modèle MediaPipe Hand Landmarker dans `~/.cache/delta-simulation/hand_landmarker.task`. Le chemin peut être remplacé avec `--model`. Le superviseur démarre automatiquement dans un thread Flask dès la confirmation de la masse cible; ne pas lancer `supervisor.py` en parallèle.

Ajouter des disques, régler leurs masses et leurs positions dans l'interface, choisir une masse cible, rendre la main virtuelle disponible et confirmer la cible. L'arrêt d'urgence interrompt les mouvements, ouvre la pince simulée et demande le retour à la position home. Le bouton de réinitialisation ne réarme le système qu'après ce retour.

## Architecture

- `app.py` sert l'interface et les API Flask, et démarre le superviseur lors de la confirmation de la masse cible. Le flux MJPEG demeure commandé depuis l'interface.
- `kinematics.py` calcule et valide les poses. Le repère monde place le plancher à `Z=0` et la base supérieure à `Z=H`.
- `simulation_state.py` conserve la géométrie, les disques, leur masse privée, la pose, les flags, les observations, la trajectoire et les événements. `/api/simulation/state` n'inclut jamais les masses.
- `motor_controller.py` convertit les poses monde vers le solveur IK et rejette chaque échantillon inaccessible; les actionneurs sont idéaux, sans simulation PID.
- `trajectory_generator.py` sélectionne le disque visible non testé le plus proche et produit une interpolation quintique.
- `robot_controller.py` exécute des trajectoires quintiques de `5 s` dans un thread annulable, à 30 échantillons/s; chaque trajet sépare les déplacements en Z des déplacements XY.
- `supervisor.py` orchestre la recherche, la prise, la mesure, le retour ou le transfert à la main; le transfert filtre la position de la main et la suit par petits déplacements.
- `vision_node.py` lit le flux avec OpenCV, détecte les disques rouges, estime la profondeur avec la largeur de la paume MediaPipe, affiche le score IA en pourcentage et publie les observations vers Flask.
- `templates/index.html` contient les commandes, les vues Plotly et caméra, l'éditeur de disques et les contrôles d'urgence.

Les masses sont envoyées par l'interface lors de l'ajout ou de la modification d'un disque, mais ne figurent pas dans l'état public consommé par la vision et le superviseur. Le capteur simulé ne révèle la masse qu'après une prise confirmée et une attente de deux secondes.

## Géométrie et séquence de travail

La géométrie initiale est `R=150`, `r=50`, `L=200`, `l=400` et `H=400 mm`. Les curseurs et l'API appliquent les plages `R=100–200`, `r=30–80`, `L=150–300`, `l=300–600` et `H=300–600 mm`, ainsi que les rapports `0,2R ≤ r ≤ 0,5R`, `1,8L ≤ l ≤ 2,2L` et `L ≤ H ≤ 2l`. Le superviseur utilise `H_work=100 mm`, `H_test=50 mm` et `H_catch=7,5 mm` en hauteur monde. Les disques peuvent être placés partout dans le carré du plancher; leur étiquette devient rouge si leur centre est hors du cercle de travail de rayon `227,5 mm`, et le superviseur ne tente pas de les saisir.

États principaux du superviseur :

`IDLE` → `SEEKING` / `WAIT_DISK` → `MOVE_ABOVE` → `DESCEND` → `GRASP` → `LIFT_TEST` → `MEASURE`.

- Masse hors tolérance de `±5 g` : `RETURN_DISK`, dépôt au sol, puis recherche suivante.
- Masse correspondante : `WAIT_HAND`, puis `TRANSFER_HAND` et `RELEASE_HAND` lorsqu'une main atteignable est détectée.
- Arrêt d'urgence : `ESTOP`, retour home en `ESTOP_RETURN`; une réinitialisation explicite reste nécessaire.
- Déplacement ou disparition d'un disque avant la prise : annulation et nouvelle sélection/planification.
- Disque retiré pendant qu'il est tenu : état `FAULT` et événement `held_disk_removed`.

Les déplacements vers un autre disque montent d'abord à la hauteur de travail, traversent ensuite le plan XY à hauteur constante et ne descendent qu'une fois au-dessus de la cible. Pendant la livraison, le superviseur réévalue régulièrement la main détectée et ne relâche le disque qu'à proximité de sa position actualisée.

Les flags d'environnement utiles sont `catch`, `grasped`, `held_disk_id`, `emergency_stop`, `lighting` et `state`. Le fond de la scène reste bleu foncé hors signalisation; il devient vert lorsque la masse cible est trouvée, rouge pendant deux secondes après une masse incorrecte, jaune pendant les autres prises et clignote en rouge à `0,5 Hz` lorsque tous les disques présents ont été testés sans correspondance.
La vue vidéo conserve en gris les segments déjà parcourus pendant la session du nœud vision et dessine en jaune les segments à parcourir.
Le pourcentage de la main provient du score de classification de latéralité renvoyé par MediaPipe; l'API Tasks ne fournit pas un score séparé de probabilité de présence d'une main.

## API de simulation

- `GET /api/simulation/state` : état public sans les masses.
- `PUT /api/simulation/disks` : remplace les 0 à 5 disques depuis l'interface.
- `PUT /api/simulation/geometry` : met à jour la géométrie et la surface du plancher.
- `POST /api/simulation/target` : confirme une masse cible positive.
- `POST /api/simulation/command` : accepte `move`, `grasp`, `release`, `lighting`, `state`, `trajectory`, `emergency` et `reset`.
- `GET /api/simulation/mass?disk_id=...` : renvoie `425` pendant la mesure, puis la masse lorsque le disque est tenu depuis deux secondes.
- `POST /api/vision/observations` : reçoit les positions détectées et la main.
- `POST /api/simulation/reset` : réarme l'arrêt d'urgence uniquement depuis la position home.

Ces routes ne comportent pas d'authentification; conserver le serveur sur la boucle locale et ne pas l'exposer à un réseau non fiable.

## Limites de la simulation

- Les actionneurs sont idéaux; il n'y a ni dynamique, ni PID, ni incertitude de capteur.
- La masse est un attribut simulé révélé par une API de capteur après l'attente prévue.
- Les disques sont des objets rigides idéalisés; la chute après relâchement est calculée sans collisions entre objets.
- MediaPipe fournit les repères de main; la hauteur est approximée depuis la taille apparente. Pour la main dessinée dans l'interface, l'échelle est calibrée sur son rendu; toute estimation par image reste approximative.
- Le planificateur valide chaque échantillon avant son exécution, mais n'effectue pas de planification de collision complète entre liens, disques et main.
- Pour la main virtuelle, activer « Hand available »; son rendu est détecté depuis l'image du flux, comme les disques. Pour une main réelle, la caméra synthétique actuelle ne constitue pas un capteur physique.

## Vérifications

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app.py kinematics.py motor_controller.py robot_controller.py simulation_state.py supervisor.py trajectory_generator.py vision_node.py
```
