# Instructions Copilot pour ce dépôt

## Aperçu et exécution

- Projet Python/HTML autonome qui simule la cinématique inverse d'un robot Delta dans une interface web Flask.
- Installer les dépendances depuis la racine : `python -m pip install -r requirements.txt`
- Lancer l'application : `python app.py`
- Ouvrir ensuite `http://127.0.0.1:5000/`. Le serveur est configuré avec le rechargement désactivé et le multithreading activé.
- Démarrer la publication vidéo dans l'interface avant de lancer le lecteur OpenCV :
  `python vision_node.py --url http://127.0.0.1:5000/video_feed`
- Quitter la fenêtre OpenCV avec `q`.

## Vérifications disponibles

Il n'y a actuellement ni suite de tests automatisés, ni configuration pytest, flake8, Ruff ou mypy, ni script de build. Les vérifications les plus ciblées disponibles sont :

- Vérifier la syntaxe de tous les modules principaux : `python -m compileall -q app.py kinematics.py vision_node.py`
- Tester directement la cinématique inverse :
  `python -c "from kinematics import inverse_kinematics; print(inverse_kinematics(0, 0, -250, 150, 50, 150, 300, base_height=500))"`
- Tester manuellement l'API depuis PowerShell :
  `Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:5000/api/ik' -ContentType 'application/json' -Body '{\"X\":0,\"Y\":0,\"Z\":-250,\"R\":150,\"r\":50,\"L\":150,\"l\":300,\"H\":500}'`
- Tester manuellement la page racine : `Invoke-WebRequest -UseBasicParsing http://127.0.0.1:5000/`

## Architecture

- `app.py` est le serveur Flask unique. Il sert `templates/index.html`, expose `/api/ik` et gère le relais MJPEG `/video_feed`.
- `kinematics.py` contient le calcul géométrique. Les coordonnées sont en millimètres : `R` est le rayon de base, `r` celui de la plateforme, `L` le bras supérieur, `l` l'avant-bras, `H` la hauteur de base et `Z` est relatif au plan de base.
- `templates/index.html` contient l'intégralité du frontend : contrôles, rendu Plotly 3D, caméra simulée sur canvas 960 x 720, disques solides, capture PNG et publication JPEG/MJPEG.
- `vision_node.py` lit le flux MJPEG avec OpenCV en tant que client séparé.
- Le flux vidéo est partagé via `_video_condition` et `_video_state` dans `app.py` ; les images sont reçues sur `/api/video/frame`, puis diffusées sur `/video_feed` comme un flux `multipart/x-mixed-replace`.
- Le dossier `versions/v0` à `versions/v4` conserve des instantanés historiques. Modifier l'application courante à la racine, sauf demande explicite portant sur une version archivée.

## Conventions propres au dépôt

- Toute modification de paramètres ou de résultats de cinématique doit rester cohérente entre `kinematics.py`, la requête `/api/ik` de `templates/index.html` et les champs attendus par le frontend.
- `/api/ik` exige les clés `X`, `Y`, `Z`, `R`, `r`, `L`, `l`; `H` est optionnel et vaut `500` côté Python. Utiliser des valeurs numériques finies et préserver les réponses JSON d'erreur avec `valid: false`.
- Les angles moteurs sont numérotés de 0 à 2 dans le code mais affichés aux utilisateurs comme bras/angles 1 à 3. Conserver les indices 0-based dans les tableaux et structures internes.
- Les limites moteur sont définies dans `kinematics.py` par `THETA_MIN_DEG` et `THETA_MAX_DEG`. Toute collision avec le sol doit être signalée avant les autres validations.
- Le frontend conserve la dernière pose valide : une solution invalide ou une collision ne remplace pas le graphique par une géométrie rejetée.
- Les unités du modèle sont en millimètres. L'air de jeu utilise `A` en m² côté interface, convertie en demi-côté du carré en millimètres pour la caméra et les disques.
- Pour le flux vidéo, conserver le format JPEG vérifié par son type MIME, son préfixe `FF D8` et son suffixe `FF D9`. La taille maximale du corps reçu est limitée à 4 MiB.
- Plotly est chargé depuis un CDN dans `index.html`; les tests hors navigateur doivent couvrir plutôt les réponses Flask et les fonctions Python.
- Ajouter les commentaires explicatifs en français, sur la ligne concernée ou juste au-dessus des étapes importantes, lors de toute modification de code.
