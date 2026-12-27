# Fraction d'éjection en échographie : qu'est-ce qui la déplace le plus, le modèle ou la formule ?

La fraction d'éjection (FE) se calcule à partir des contours du ventricule gauche. Un modèle de segmentation peut la déplacer ; la formule de calcul aussi. 500 patients du jeu CAMUS, validation croisée par patient, trois graines, quinze réseaux. [Protocole](protocole.md) écrit et publié avant l'entraînement.

## Résultat
| Sur la FE | Écart absolu moyen, en points [IC à 95 %] |
|---|---|
| Changer de formule, mêmes contours d'expert | 7,7 [7,5 ; 7,9] |
| Erreur du modèle | 4,8 [4,4 ; 5,1] |
| Prédire la même valeur pour tous | 9,5 [8,9 ; 10,2] |

- **C1 (principal)** : l'erreur du modèle est inférieure de 2,9 points [2,5 ; 3,3] à l'écart total dû à la formule.
- **C1 bis** : après avoir retiré à chaque source son biais moyen, c'est l'inverse. L'erreur du modèle dépasse de 2,7 points [2,4 ; 3,1] ce qui reste de l'écart entre formules. La formule décale presque tous les patients dans le même sens ; le modèle se trompe dans les deux sens. Biais et écart-type : 7,7 et 2,6 points pour la formule ; −0,1 à −0,6 et environ 6,4 pour le modèle.
- **C2** : le modèle fait mieux qu'une prédiction constante, de 4,7 points [4,0 ; 5,5].

Les deux formules sont deux conventions de la méthode de Simpson : la longueur du ventricule mesurée à chaque instant (recommandation ASE/EACVI), ou la plus grande des quatre longueurs utilisée partout (script fourni avec CAMUS, dont vient la FE du jeu). L'écart entre les deux était connu avant l'entraînement ; l'erreur du modèle ne l'était pas.

## Changements de catégorie
Catégories : moins de 40 %, 40 à 49 %, 50 % et plus. Ce sont des seuils sur une FE calculée, pas des diagnostics. Changer de formule fait changer 219 patients sur 500 ; remplacer l'expert par le modèle, à formule égale (longueur propre), 114 à 120 selon la graine (140 à 157 avec la longueur commune).

## Un bon Dice garantit-il une bonne FE ?
Non. Le Dice moyen du ventricule est de 0,938 [0,936 ; 0,940]. Dans la moitié des patients au Dice le plus haut, 21 % ont plus de 5 points d'erreur sur la FE et 1,6 % plus de 10 ; dans l'autre moitié, 53 % et 12 %. Corrélation de Spearman entre Dice et erreur : −0,44.

L'erreur est de 3,9 points quand les deux vues sont de bonne qualité (175 patients), 5,1 en qualité moyenne (231) et 5,6 en mauvaise qualité (94).

## Limites
- Un seul centre, un seul expert par image : on ne sait pas si 4,8 points est plus ou moins que le désaccord entre deux lecteurs.
- La FE de référence vient des mêmes images 2D, pas d'une IRM.
- Un seul type de modèle, entraînement court, sans recherche de réglages.
- Les plis partagent des patients d'entraînement : les intervalles n'en tiennent pas compte.
- C1 compare deux grandeurs de même unité mais de nature différente ; il se lit avec C1 bis.

## Refaire les calculs
```
pip install -r requirements.txt
python src/preparer.py --brut brut --sortie donnees
python src/entrainer.py --donnees donnees --sortie predictions
python src/evaluer.py --brut brut --donnees donnees --predictions predictions --sortie results
```
Résultats complets : `results/resultats.json` et `results/par_patient.json`. Le recalcul fait sur une autre machine à partir des mêmes prédictions donne les mêmes valeurs, à l'arrondi près.

## Licences
Projet de recherche non commercial, pas un dispositif médical. Données : CAMUS, Leclerc S. et al., *Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography*, IEEE Transactions on Medical Imaging, 2019, CC BY-NC-SA 4.0. Les résultats par patient, qui en dérivent, suivent la même licence. Code : MIT.
