const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("C:/Users/user/.claude/skills/synced/3b374a07-c3c5-4c5c-b087-ba96788d8af7_f157a01e-768d-4877-8d7a-461c68454a79/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || "presentation.pptx";
const IMG = (f) => path.join(__dirname, f);

const THEME = {
  name: "Radiograph",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0E1A24", lt1: "FFFFFF", dk2: "2B3E4E", lt2: "EEF2F5",
    accent1: "E8702A", accent2: "2A8C9E", accent3: "7A8B99", accent4: "C9D6DF",
    accent5: "B23A3A", accent6: "3E7C4F", hlink: "2A8C9E", folHlink: "7A8B99",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Détection et segmentation de fractures osseuses — FracAtlas";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.7, w: 8.8, h: 1.5, fontSize: 38, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.3, w: 8.8, h: 0.8, fontSize: 18, color: C.accent4, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 26, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "FracAtlas · Détection et segmentation de fractures", options: { x: 0.5, y: 5.2, w: 6, h: 0.3, fontSize: 9, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 9, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 26, bold: true, color: C.background1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 9, color: C.accent4, align: "right" },
});

// ---------- helpers ----------
let objN = 0;
const nm = (s) => `${s}_${++objN}`;
function badge(slide, x, y, n, d = 0.42, fill = C.accent1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: nm("badge") });
  slide.addText(String(n), { x, y, w: d, h: d, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: nm("badgeNum") });
}
function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" }, objectName: nm("card") });
}
function bullets(items, opts = {}) {
  return items.map((t, i) => ({ text: t, options: { bullet: { indent: 12 }, breakLine: i < items.length - 1, paraSpaceAfter: opts.space ?? 4 } }));
}
function stat(slide, x, y, w, value, label, color = C.accent1, size = 30, labelColor = C.text2) {
  slide.addText(value, { x, y, w, h: 0.55, fontSize: size, bold: true, color, margin: 0, isTextBox: true, objectName: nm("statValue") });
  slide.addText(label, { x, y: y + 0.55, w, h: 0.4, fontSize: 11, color: labelColor, margin: 0, valign: "top", isTextBox: true, objectName: nm("statLabel") });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
const chartFrame = () => ({
  ...chartText,
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.accent3, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
  valGridLine: { color: "DDE3E8", size: 0.5 }, catGridLine: { style: "none" },
  dataLabelFontSize: 9, dataLabelColor: HEX.dk2,
  legendFontSize: 10, legendColor: HEX.dk2,
});

// ---------- 1. Title ----------
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Détection et segmentation de fractures osseuses", { placeholder: "title" });
s.addText("FracAtlas · morphologie mathématique · YOLO11-seg · application Streamlit", { placeholder: "body" });
s.addImage({ path: IMG("ops_row.jpg"), x: 0, y: 3.5, w: 10, h: 10 * 260 / 1706, altText: "Bande d'opérateurs morphologiques appliqués à une radiographie d'épaule", objectName: "heroStrip" });
s.addText("Prototype éducatif et de recherche — pas un dispositif médical", { x: 0.6, y: 3.05, w: 8.8, h: 0.3, fontSize: 11, italic: true, color: C.accent3, margin: 0, isTextBox: true, objectName: "disclaimer" });
s.addNotes("Projet complet : des données brutes FracAtlas jusqu'à une application Streamlit, avec une étude de l'apport de la morphologie mathématique au prétraitement.");

// ---------- 2. Problématique ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Problématique : des fractures rares, fines et difficiles à voir", { placeholder: "title" });
card(s, 0.5, 1.25, 3.0, 3.75, C.text1);
stat(s, 0.8, 1.45, 2.5, "4 083", "radiographies FracAtlas", C.background1, 32, C.accent4);
stat(s, 0.8, 2.6, 2.5, "17,6 %", "seulement sont fracturées (719)", C.accent1, 32, C.accent4);
stat(s, 0.8, 3.75, 2.5, "924", "fractures annotées en polygones", C.background1, 32, C.accent4);
const pb = [
  ["Classes déséquilibrées", "Environ 1 image sur 6 est fracturée : un modèle naïf « pas de fracture » a 82 % d'exactitude."],
  ["Fractures fines", "Traits sombres de quelques pixels, faciles à confondre avec le bruit ou les bords d'os."],
  ["Images hétérogènes", "5 régions anatomiques, tailles de 373×454 à 2880×2304 px, gris ou couleur."],
  ["Question de recherche", "Localiser automatiquement les fractures — et la morphologie mathématique aide-t-elle ?"],
];
pb.forEach(([h, t], i) => {
  const y = 1.25 + i * 0.95;
  badge(s, 3.85, y + 0.05, i + 1);
  s.addText(h, { x: 4.4, y, w: 5.1, h: 0.32, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: nm("pbHead") });
  s.addText(t, { x: 4.4, y: y + 0.33, w: 5.1, h: 0.55, fontSize: 12, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: nm("pbBody") });
});
s.addNotes("La difficulté est double : peu d'exemples positifs, et des lésions très petites par rapport à l'image.");

// ---------- 3. Solution ----------
pres.addSection({ title: "Solution" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Solution" });
s.addText("Solution proposée : un pipeline de bout en bout", { placeholder: "title" });
const steps = [
  ["Données", ["Téléchargement Figshare + MD5", "Audit et corrections", "COCO → YOLO-seg", "Split 70/15/15 stratifié"]],
  ["Prétraitement", ["CLAHE", "Morphologie : top-hat, black-hat, gradient…", "8 stratégies comparées"]],
  ["Modèles", ["YOLO11n-seg : localiser et segmenter", "EfficientNet-B0 : classer l'image"]],
  ["Évaluation", ["Sélection sur validation", "Test gelé, évalué une fois", "IC bootstrap 95 %"]],
  ["Application", ["Streamlit, 5 pages", "Upload → verdict + masque", "Avertissement médical"]],
];
const sw = 1.66, gap = 0.17;
steps.forEach(([h, items], i) => {
  const x = 0.5 + i * (sw + gap);
  card(s, x, 1.3, sw, 2.9);
  badge(s, x + 0.15, 1.45, i + 1);
  s.addText(h, { x: x + 0.15, y: 1.97, w: sw - 0.3, h: 0.35, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: nm("stepHead") });
  s.addText(bullets(items, { space: 6 }), { x: x + 0.12, y: 2.4, w: sw - 0.22, h: 2.4, fontSize: 11, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: nm("stepBody") });
});
s.addText("Chaque étape est un script indépendant ; un orchestrateur enchaîne tout et reprend après une interruption.", { x: 0.5, y: 4.45, w: 9.0, h: 0.5, fontSize: 13, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "pipelineNote" });
s.addNotes("Chaque étape est un script Python indépendant ; un orchestrateur reprend là où il s'est arrêté.");

// ---------- 4. Données ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Solution" });
s.addText("Données : FracAtlas audité avant tout entraînement", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Non fracturées", labels: ["Jambe", "Main", "Mixte", "Hanche", "Épaule"], values: [1912, 900, 292, 169, 91] },
  { name: "Fracturées", labels: ["Jambe", "Main", "Mixte", "Hanche", "Épaule"], values: [212, 381, 106, 10, 10] },
], {
  x: 0.5, y: 1.2, w: 5.0, h: 3.85, barDir: "bar", barGrouping: "stacked", chartColors: [HEX.accent4, HEX.accent1],
  showTitle: true, title: "Images par région anatomique", titleFontSize: 12, titleColor: HEX.dk1,
  showLegend: true, legendPos: "b", showValue: false, catAxisOrientation: "maxMin", valAxisMaxVal: 2200,
  ...chartFrame(), objectName: "regionsChart", altText: "Images par région : jambe 2124 (212 fracturées), main 1281 (381), mixte 398 (106), hanche 179 (10), épaule 101 (10)",
});
const audit = [
  ["2 images dans les deux dossiers", "Classées fracturées : le CSV et les annotations COCO concordent."],
  ["25 orientations EXIF", "Appliquées partout : les polygones suivent l'image pivotée."],
  ["12 groupes de doublons (27 images)", "Chaque groupe reste dans un seul split : pas de fuite."],
  ["Split 2 854 / 615 / 614", "Stratifié fracture × région, graine 42, vérifié sans fuite."],
];
audit.forEach(([h, t], i) => {
  const y = 1.25 + i * 0.97;
  badge(s, 5.85, y + 0.03, i + 1, 0.36, C.accent2);
  s.addText(h, { x: 6.35, y, w: 3.15, h: 0.3, fontSize: 13, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: nm("auditHead") });
  s.addText(t, { x: 6.35, y: y + 0.31, w: 3.15, h: 0.58, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: nm("auditBody") });
});
s.addNotes("Les annotations manquantes ne sont jamais traitées comme des négatifs : seuls les négatifs confirmés reçoivent un fichier de labels vide.");

// ---------- 5. Architecture ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Solution" });
s.addText("Architecture : des modules indépendants, un orchestrateur", { placeholder: "title" });
const mods = [
  ["dataset/", "download · inspect · convert · split · build_variant"],
  ["preprocessing/", "morphology · image_preprocessing (stratégies)"],
  ["models/", "train_yolo · train_classifier · inference"],
  ["evaluation/", "métriques · compare · bootstrap · report"],
];
const mw = 2.0, mg = 0.33;
mods.forEach(([h, t], i) => {
  const x = 0.5 + i * (mw + mg);
  card(s, x, 1.3, mw, 1.35, C.text1);
  s.addText(h, { x: x + 0.15, y: 1.4, w: mw - 0.3, h: 0.35, fontSize: 14, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: nm("modHead") });
  s.addText(t, { x: x + 0.15, y: 1.78, w: mw - 0.3, h: 0.8, fontSize: 11, color: C.background1, margin: 0, valign: "top", isTextBox: true, objectName: nm("modBody") });
  if (i < mods.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + mw + 0.05, y: 1.85, w: 0.23, h: 0.25, fill: { color: C.accent3 }, line: { type: "none" }, objectName: nm("arrow") });
});
card(s, 0.5, 2.95, 9.0, 0.6);
s.addText([{ text: "experiments/run_experiments.py", options: { bold: true, color: C.text1 } }, { text: "  — enchaîne exp1→exp8, sélection, déploiement, évaluation test ; reprise automatique", options: { color: C.text2 } }],
  { x: 0.7, y: 2.95, w: 8.6, h: 0.6, fontSize: 12, valign: "middle", margin: 0, isTextBox: true, objectName: "orchestrator" });
card(s, 0.5, 3.8, 4.35, 1.0);
s.addText([{ text: "Application  ", options: { bold: true, color: C.text1, breakLine: true } }, { text: "app.py + pages/ charge models/weights/fracture_yolo_seg.pt et sa stratégie de prétraitement (métadonnées .meta.json)", options: { color: C.text2 } }],
  { x: 0.7, y: 3.88, w: 4.0, h: 1.05, fontSize: 11, valign: "top", margin: 0, isTextBox: true, objectName: "appBox" });
card(s, 5.15, 3.8, 4.35, 1.0);
s.addText([{ text: "Pile technique  ", options: { bold: true, color: C.text1, breakLine: true } }, { text: "Python 3.11 · PyTorch 2.5 (CUDA) · Ultralytics 8.3 · OpenCV · scikit-learn · Streamlit — GPU RTX 3050 6 Go", options: { color: C.text2 } }],
  { x: 5.35, y: 3.88, w: 4.0, h: 1.05, fontSize: 11, valign: "top", margin: 0, isTextBox: true, objectName: "stackBox" });
s.addNotes("Tests : 31 tests unitaires (pytest) et un test de bout en bout de l'application avec Playwright.");

// ---------- 6. Morphologie ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Solution" });
s.addText("Morphologie : rehausser les traits de fracture", { placeholder: "title" });
s.addImage({ path: IMG("ops_row.jpg"), x: 0.5, y: 1.15, w: 9.0, h: 9.0 * 260 / 1706, altText: "CLAHE, érosion, dilatation, ouverture, fermeture, top-hat, black-hat, gradient sur une même radiographie", objectName: "opsStrip" });
const morph = [
  ["Top-hat blanc", "I − ouverture(I)", "isole les petits détails clairs"],
  ["Black-hat", "fermeture(I) − I", "isole les fins détails sombres : les traits de fracture"],
  ["Gradient", "dilatation − érosion", "souligne les contours osseux"],
];
morph.forEach(([h, f, t], i) => {
  const x = 0.5 + i * 3.1;
  card(s, x, 2.75, 2.8, 1.45);
  s.addText(h, { x: x + 0.15, y: 2.83, w: 2.5, h: 0.32, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: nm("morphHead") });
  s.addText(f, { x: x + 0.15, y: 3.17, w: 2.5, h: 0.3, fontSize: 13, italic: true, color: C.accent1, margin: 0, isTextBox: true, objectName: nm("morphFormula") });
  s.addText(t, { x: x + 0.15, y: 3.5, w: 2.5, h: 0.62, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: nm("morphBody") });
});
s.addText(bullets([
  "Le résultat est ajouté (top-hat, gradient) ou soustrait (black-hat) à l'image CLAHE : seule l'intensité change, jamais la géométrie, donc les masques restent valides.",
  "Noyaux définis pour 640 px puis mis à l'échelle de chaque image ; forme, taille et itérations configurables.",
]), { x: 0.5, y: 4.3, w: 9.0, h: 0.85, fontSize: 11, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: "morphNotes" });
s.addNotes("La bande montre le noyau 11 px. L'ouverture et la fermeture lissent l'image : elles risquent d'effacer ou de combler une fine ligne de fracture.");

// ---------- 7. Protocole ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Solution" });
s.addText("Protocole : 8 prétraitements, un budget identique, test gelé", { placeholder: "title" });
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
const exps = [
  ["exp1", "Image d'origine"], ["exp2", "CLAHE"], ["exp3", "CLAHE + ouverture (k = 5)"], ["exp4", "CLAHE + fermeture (k = 5)"],
  ["exp5", "CLAHE + top-hat (k = 11)"], ["exp6", "CLAHE + black-hat (k = 11)"], ["exp7", "CLAHE + gradient (k = 3, poids 0,5)"], ["exp8", "CLAHE + black-hat + gradient"],
];
s.addTable([[hdr("Exp."), hdr("Prétraitement")], ...exps.map(([a, b], i) => [
  { text: a, options: { bold: true, color: C.text1, fill: { color: i % 2 ? C.background1 : C.background2 } } },
  { text: b, options: { color: C.text2, fill: { color: i % 2 ? C.background1 : C.background2 } } }])],
  { x: 0.5, y: 1.2, w: 4.6, colW: [0.8, 3.8], rowH: 0.4, fontSize: 12, valign: "middle", margin: [0, 6, 0, 6], border: { type: "none" }, objectName: "expTable" });
const rules = [
  ["Même entraînement", "YOLO11n-seg, 640 px, 30 epochs, patience 10, mêmes augmentations (pas de flip vertical)."],
  ["Sélection sur validation", "Critère : mask mAP50 ; départage : ROC-AUC. Seuil de décision réglé pour le F1."],
  ["Test évalué une seule fois", "Seuils et post-traitement figés avant l'évaluation des 614 images de test."],
  ["exp8 dérivée des résultats", "Combine les deux meilleures stratégies morphologiques sur validation."],
];
rules.forEach(([h, t], i) => {
  const y = 1.2 + i * 0.98;
  badge(s, 5.45, y + 0.02, i + 1, 0.36);
  s.addText(h, { x: 5.95, y, w: 3.55, h: 0.3, fontSize: 13, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: nm("ruleHead") });
  s.addText(t, { x: 5.95, y: y + 0.31, w: 3.55, h: 0.6, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: nm("ruleBody") });
});
s.addNotes("Règle d'honnêteté : aucune décision n'est prise en regardant le test.");

// ---------- 8. Modèles ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Solution" });
s.addText("Deux modèles complémentaires : localiser et classer", { placeholder: "title" });
const models = [
  ["YOLO11n-seg", "Où est la fracture ?", ["Segmentation d'instances, 1 classe « fracture »", "Boîtes + masques par fracture", "Verdict image : confiance max ≥ seuil", "Batch 16, cache disque, rotation ±10°, mosaïque"]],
  ["EfficientNet-B0", "Y a-t-il une fracture ?", ["Classifieur binaire pré-entraîné ImageNet", "Entrée letterbox 384 px", "Perte pondérée (pos_weight) contre le déséquilibre", "Arrêt précoce sur l'AUC de validation"]],
];
models.forEach(([h, q, items], i) => {
  const x = 0.5 + i * 4.65;
  card(s, x, 1.25, 4.35, 3.4, i === 0 ? C.text1 : C.background2);
  const fg = i === 0 ? C.background1 : C.text1;
  s.addText(h, { x: x + 0.3, y: 1.45, w: 3.8, h: 0.45, fontSize: 22, bold: true, color: i === 0 ? C.accent1 : C.accent2, margin: 0, isTextBox: true, objectName: nm("modelName") });
  s.addText(q, { x: x + 0.3, y: 1.92, w: 3.8, h: 0.35, fontSize: 14, italic: true, color: fg, margin: 0, isTextBox: true, objectName: nm("modelQ") });
  s.addText(bullets(items, { space: 8 }), { x: x + 0.3, y: 2.45, w: 3.8, h: 2.1, fontSize: 14, color: fg, valign: "top", margin: 0, isTextBox: true, objectName: nm("modelBody") });
});
s.addNotes("Le classifieur sert de référence pour le verdict image ; YOLO apporte la localisation.");

// ---------- 9. Métriques ----------
pres.addSection({ title: "Résultats" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Résultats" });
s.addText("Métriques : trois niveaux d'évaluation", { placeholder: "title" });
const mets = [
  ["Image", "Fracture ou non ?", ["Sensibilité : fractures détectées", "Spécificité : sains bien classés", "Précision, F1, exactitude", "ROC-AUC (indépendante du seuil)"]],
  ["Détection", "Bonne région ?", ["Box mAP50 : boîte correcte si IoU ≥ 0,5", "Box mAP50-95 : IoU de 0,5 à 0,95", "Précision et rappel par instance"]],
  ["Segmentation", "Bon contour ?", ["Mask mAP50 (critère de sélection)", "Dice = 2 × intersection / (aire A + aire B)", "IoU = intersection / union", "Sur les images fracturées"]],
];
mets.forEach(([h, q, items], i) => {
  const x = 0.5 + i * 3.1;
  card(s, x, 1.25, 2.8, 2.9);
  badge(s, x + 0.2, 1.4, i + 1);
  s.addText(h, { x: x + 0.75, y: 1.4, w: 1.9, h: 0.42, fontSize: 16, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: nm("metHead") });
  s.addText(q, { x: x + 0.2, y: 1.95, w: 2.45, h: 0.3, fontSize: 12, italic: true, color: C.accent1, margin: 0, isTextBox: true, objectName: nm("metQ") });
  s.addText(bullets(items, { space: 6 }), { x: x + 0.2, y: 2.35, w: 2.45, h: 2.0, fontSize: 11, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: nm("metBody") });
});
s.addText("Incertitude : intervalles de confiance à 95 % par bootstrap (2 000 rééchantillonnages des images de test).",
  { x: 0.5, y: 4.4, w: 9.0, h: 0.4, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "bootNote" });

// ---------- 10. Comparaison des stratégies ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Résultats" });
s.addText("Le black-hat localise le mieux, l'ouverture nuit", { placeholder: "title" });
const lbl = ["Original", "CLAHE", "Ouverture", "Fermeture", "Top-hat", "Black-hat", "Gradient", "Combo"];
s.addChart(pres.charts.BAR, [
  { name: "Validation", labels: lbl, values: [0.287, 0.270, 0.226, 0.229, 0.244, 0.315, 0.246, 0.295] },
  { name: "Test", labels: lbl, values: [0.293, 0.294, 0.228, 0.246, 0.294, 0.315, 0.258, 0.307] },
], {
  x: 0.5, y: 1.15, w: 6.0, h: 3.9, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent4, HEX.accent1],
  showTitle: true, title: "Mask mAP50 par stratégie (exp1 → exp8)", titleFontSize: 12, titleColor: HEX.dk1,
  showLegend: true, legendPos: "t", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  valAxisMinVal: 0, valAxisMaxVal: 0.4, valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 9,
  ...chartFrame(), objectName: "strategyChart", altText: "Mask mAP50 validation et test pour les 8 stratégies ; black-hat 0,315 sur les deux",
});
card(s, 6.8, 1.15, 2.7, 3.9);
s.addText([
  { text: "0,315", options: { fontSize: 30, bold: true, color: C.accent1, breakLine: true } },
  { text: "mask mAP50 de exp6 (black-hat), en validation comme en test", options: { fontSize: 11, color: C.text2, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Ouverture / fermeture : 0,23–0,25 — elles effacent ou comblent les fines lignes.", options: { fontSize: 11, color: C.text2, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Entre les meilleures stratégies, les écarts restent dans les IC bootstrap.", options: { fontSize: 11, color: C.text2 } },
], { x: 7.0, y: 1.3, w: 2.35, h: 3.6, valign: "top", margin: 0, isTextBox: true, objectName: "strategyTakeaway" });
s.addNotes("exp6 est retenu sur la validation (critère fixé à l'avance), puis confirmé sur le test.");

// ---------- 11. Modèle déployé ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Résultats" });
s.addText("Modèle déployé (exp6, CLAHE + black-hat) sur le test", { placeholder: "title" });
const ks = [["0,315", "Mask mAP50"], ["0,417", "Dice (images fracturées)"], ["75,2 %", "Sensibilité"], ["91,5 %", "Spécificité"], ["0,855", "ROC-AUC"]];
ks.forEach(([v, l], i) => stat(s, 0.5 + i * 1.84, 1.15, 1.7, v, l, i < 2 ? C.accent1 : C.text1, 28));
s.addImage({ path: IMG("tp.jpg"), x: 0.5, y: 2.3, w: 9.0, h: 9.0 * 420 / 1545, altText: "Exemple vrai positif : image prétraitée, vérité terrain en vert, prédiction en orange (confiance max 0,78)", objectName: "tpExample" });
s.addText("Vrai positif du test : entrée prétraitée · vérité terrain · prédiction (confiance max 0,78)",
  { x: 0.5, y: 4.82, w: 9.0, h: 0.3, fontSize: 10, italic: true, color: C.accent3, margin: 0, isTextBox: true, objectName: "tpCaption" });
s.addNotes("614 images de test, seuil 0,05 fixé sur la validation. F1 image 0,701, box mAP50 0,305.");

// ---------- 12. YOLO vs classifieur ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Résultats" });
s.addText("Pour le verdict, le classifieur dédié fait mieux que YOLO", { placeholder: "title" });
const ml = ["F1", "Sensibilité", "Spécificité", "ROC-AUC"];
s.addChart(pres.charts.BAR, [
  { name: "YOLO exp6", labels: ml, values: [0.701, 0.752, 0.915, 0.855] },
  { name: "EfficientNet-B0", labels: ml, values: [0.761, 0.789, 0.939, 0.927] },
], {
  x: 0.5, y: 1.15, w: 5.6, h: 3.9, barDir: "col", barGapWidthPct: 70, chartColors: [HEX.accent1, HEX.accent2],
  showTitle: true, title: "Classification image — jeu de test (614 images)", titleFontSize: 12, titleColor: HEX.dk1,
  showLegend: true, legendPos: "t", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0",
  ...chartFrame(), objectName: "clsChart", altText: "YOLO exp6 contre EfficientNet-B0 sur le test : F1, sensibilité, spécificité, ROC-AUC",
});
const cmp = [
  ["AUC 0,927 contre 0,855", "IC 95 % : [0,894 ; 0,954] contre [0,808 ; 0,897] — écart net."],
  ["YOLO garde un rôle", "Il est le seul à indiquer où se trouve la fracture."],
  ["Piste naturelle", "Classifieur pour le verdict, YOLO pour la localisation."],
];
cmp.forEach(([h, t], i) => {
  const y = 1.25 + i * 1.25;
  badge(s, 6.4, y + 0.02, i + 1, 0.36, C.accent2);
  s.addText(h, { x: 6.9, y, w: 2.6, h: 0.32, fontSize: 13, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: nm("cmpHead") });
  s.addText(t, { x: 6.9, y: y + 0.33, w: 2.6, h: 0.75, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: nm("cmpBody") });
});
s.addNotes("Le score YOLO (confiance max) classe bien les images mais n'est pas une probabilité calibrée.");

// ---------- 13. Application ----------
pres.addSection({ title: "Livraison" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Livraison" });
s.addText("Application Streamlit : de la radiographie au masque", { placeholder: "title" });
s.addImage({ path: IMG("app_crop.jpg"), x: 0.5, y: 1.2, w: 3.75 * 916 / 792, h: 3.75, altText: "Capture de la page Fracture Detection : verdict Fracture, confiance 37,3 %, prédiction annotée", objectName: "appShot" });
const pages = [
  ["Accueil", "présentation et avertissement médical"],
  ["Détection", "upload, seuil réglable, verdict, masque, téléchargements"],
  ["Morphologie", "essai interactif des opérateurs et noyaux"],
  ["Performances", "métriques, courbes, comparaison des expériences"],
  ["À propos", "données, méthode, limites"],
];
pages.forEach(([h, t], i) => {
  const y = 1.2 + i * 0.6;
  badge(s, 5.15, y, i + 1, 0.36);
  s.addText([{ text: h + " — ", options: { bold: true, color: C.text1 } }, { text: t, options: { color: C.text2 } }],
    { x: 5.65, y: y - 0.05, w: 3.85, h: 0.48, fontSize: 12, valign: "middle", margin: 0, isTextBox: true, objectName: nm("pageItem") });
});
card(s, 5.15, 4.15, 4.35, 0.8, C.text1);
s.addText("Vérifié : 31/31 tests unitaires · test navigateur Playwright · 5/6 radios correctes en ligne de commande",
  { x: 5.3, y: 4.15, w: 4.05, h: 0.8, fontSize: 11, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: "qaBox" });
s.addNotes("Lancement : streamlit run app.py, puis http://localhost:8501. Le projet est livré en archive ZIP (code, poids, résultats).");

// ---------- 14. Limites & perspectives ----------
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Livraison" });
s.addText("Limites et perspectives", { placeholder: "title" });
const cols = [
  ["Limites", C.accent4, [
    "30 epochs seulement : 7 entraînements sur 8 progressaient encore",
    "Dice ≈ 0,42 : fractures petites, polygones d'annotation grossiers",
    "Score YOLO non calibré",
    "Seuls les doublons exacts sont détectés",
  ]],
  ["Perspectives", C.accent1, [
    "Entraîner exp6 plus longtemps (100 epochs) et tester yolo11s-seg",
    "Combiner classifieur (verdict) et YOLO (localisation)",
    "Rechercher les quasi-doublons",
    "Validation externe sur d'autres hôpitaux",
  ]],
];
cols.forEach(([h, col, items], i) => {
  const x = 0.5 + i * 4.65;
  card(s, x, 1.25, 4.35, 3.2, C.text2);
  s.addText(h, { x: x + 0.3, y: 1.4, w: 3.8, h: 0.45, fontSize: 20, bold: true, color: col, margin: 0, isTextBox: true, objectName: nm("closeHead") });
  s.addText(bullets(items, { space: 8 }), { x: x + 0.3, y: 1.95, w: 3.8, h: 2.55, fontSize: 13, color: C.background1, valign: "top", margin: 0, isTextBox: true, objectName: nm("closeBody") });
});
s.addText("Prototype éducatif et de recherche : ne doit jamais servir à un diagnostic ou une décision de traitement.",
  { x: 0.5, y: 4.75, w: 9.0, h: 0.35, fontSize: 11, italic: true, color: C.accent4, margin: 0, isTextBox: true, objectName: "finalDisclaimer" });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})();
