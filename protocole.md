# Protocole, fixé avant tout entraînement

## Question
La fraction d'éjection (FE) se calcule à partir des contours du ventricule gauche. Un modèle de segmentation peut la déplacer ; la formule de calcul aussi. **Lequel des deux déplace le plus la FE ?** Et un bon Dice garantit-il une bonne FE ?

## Constat fait avant ce protocole, sans aucun modèle
En vérifiant le calcul sur les contours des experts, deux conventions de la méthode biplane des disques (Simpson) ont donné des FE différentes :
- **longueur propre** : à chaque instant, la longueur du ventricule mesurée à cet instant. C'est conforme aux recommandations ASE/EACVI (Lang et al., 2015) ;
- **longueur commune** : la plus grande des quatre longueurs, pour la diastole et la systole. C'est ce que fait le script fourni avec CAMUS, qui avertit que l'implémentation change les valeurs. La FE du jeu suit cette convention.

Avec les mêmes contours, l'écart moyen est d'environ 7,7 points, dans le même sens chez 499 patients sur 500. En passant de la longueur commune à la longueur propre, 219 patients sur 500 changent de catégorie (moins de 40 %, 40 à 49 %, 50 % et plus), tous vers le haut. Ce sont des seuils appliqués à une FE calculée, pas des diagnostics. Ce chiffre était donc connu avant d'entraîner. Celui du modèle ne l'est pas.

## Données
CAMUS (Leclerc et al., 2019), 500 patients, vues 2 et 4 cavités, fin de diastole (ED) et fin de systole (ES), contours d'un expert. CC BY-NC-SA 4.0, recherche non commerciale. Copie publique `miyuki17/CAMUS_public` sur Hugging Face, révision notée dans `src/preparer.py`. Aucun patient n'est exclu.

## Modèle
U-Net 2D, encodeur ResNet-18 préentraîné ImageNet, quatre classes (fond, ventricule, myocarde, oreillette), un seul réseau pour les deux vues et les deux instants. Images réduites à 256 × 256, divisées par 255 puis centrées-réduites par image.

Réglages fixes, sans recherche : 30 époques, lot de 16, AdamW 3e-4 (décroissance 1e-4), cosinus, Dice (hors fond) + entropie croisée, précision mixte. Rotations ± 10°, échelle ± 10 %, translation ± 5 %, contraste et luminosité ± 0,15. Pas de retournement : l'orientation des vues est fixe. Dernière époque, sans choix sur une validation.

Validation croisée à 5 plis par patient, équilibrés sur la FE fournie, trois graines : 15 réseaux. Les probabilités sont ramenées à la taille d'origine avant de calculer Dice et volumes.

## Calcul de la FE (`src/simpson.py`)
Plus grande composante du ventricule, trous bouchés. Base : milieu du contact entre ventricule et oreillette ; apex : point le plus éloigné ; 20 disques. S'il n'y a pas de contact, extrémité basse du grand axe. Ces cas sont comptés, mais ce ne sont pas des échecs : un interstice de 3 pixels suffit. Même code pour les experts et pour le modèle. Convention principale : longueur propre.

Volume impossible à calculer (ventricule absent) : la FE du patient est remplacée par la moyenne des FE d'entraînement du pli, et le cas est compté.

## Contrastes, appariés par patient, intervalle à 95 % par rééchantillonnage des patients (10 000 tirages)
Erreur du modèle : |FE modèle − FE expert|, même convention, moyennée sur les trois graines.
- **C1 (principal)** : erreur du modèle − écart dû à la convention, |FE propre − FE commune| sur les contours de l'expert. Intervalle entièrement sous 0 : l'écart total dû à la formule dépasse l'erreur du modèle. Entièrement au-dessus : l'inverse. Sinon : non conclu. L'écart de la formule étant connu (7,7 points), C1 revient à comparer l'erreur du modèle à cette valeur.
- **C1 bis (secondaire, descriptif)** : même différence après avoir retiré à chaque source son biais moyen. C1 porte sur l'écart total, C1 bis sur ce qui resterait après recalage. Les deux sont toujours donnés ensemble.
- **C2** : erreur du modèle − erreur d'une prédiction constante (FE moyenne des patients d'entraînement du pli). Gain utile si l'intervalle est entièrement sous −2 points ; sinon, non établi.

## Dice et FE, descriptif
Dice du ventricule par patient (moyenne des quatre images). Corrélation de Spearman avec l'erreur de FE. Part des patients dont l'erreur dépasse 5 et 10 points parmi ceux dont le Dice est au-dessus de la médiane, et parmi les autres.

## Autres mesures descriptives
Dice par structure, vue et instant ; biais et limites d'agrément de la FE et des volumes ; patients changeant de catégorie à cause du modèle, dans chaque convention, à côté de ceux qui en changent à cause de la formule ; résultats selon la qualité d'image ; écart-type entre graines.

## Cas montrés dans le portfolio
Graine 0. Patients classés par erreur de FE (longueur propre, puis identifiant) : rangs les plus proches des centiles 50 et 95. Troisième cas : parmi les patients dont le Dice est au-dessus de la médiane, celui dont l'erreur est la plus grande. Quatrième : le patient dont l'écart dû à la formule est médian.

## Limites connues d'avance
- Un seul centre, un seul expert par image : pas de comparaison au désaccord entre lecteurs.
- La FE de référence vient des mêmes images 2D, pas d'une IRM.
- Un seul type de modèle, court. Le préentraînement ImageNet ne vient pas de l'échographie.
- Les plis partagent des patients d'entraînement : l'intervalle n'en tient pas compte.
- C1 compare un écart moyen de même unité mais de nature différente : la formule décale presque tous les patients dans le même sens, le modèle peut se tromper dans les deux sens. Le biais et la dispersion seront donnés pour les deux.
