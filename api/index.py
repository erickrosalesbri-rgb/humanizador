import os
import sys
import json
import re
import uuid
import math
import difflib
import html
import base64
import io
from collections import Counter
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict, field

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

import numpy as np
import nltk
import textstat
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics.charts.barcharts import VerticalBarChart

import urllib.request
import urllib.error

# ── CONFIGURACIÓN ────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
HTML_FILE = Path(__file__).parent.parent / "public" / "index.html"

# ── NLTK BOOTSTRAP ───────────────────────────────────────
for _p, _pkg in [("tokenizers/punkt", "punkt"), ("corpora/stopwords", "stopwords")]:
    try: nltk.data.find(_p)
    except LookupError: nltk.download(_pkg, quiet=True)

# ── CONEXIÓN CON GROQ ────────────────────────────────────
def call_groq(system_prompt, user_prompt, temperature=0.9):
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature
    }
    data = json.dumps(payload).encode("utf-8")
    for intento in range(3):
        req = urllib.request.Request(
            GROQ_URL, data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"].strip()
                if content.startswith("```"):
                    content = re.sub(r'^```[a-z]*\n', '', content)
                    content = re.sub(r'\n```$', '', content)
                return content
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code in (429, 503) and intento < 2:
                import time; time.sleep(3); continue
            raise RuntimeError(f"Groq HTTP {e.code}: {detail}")
        except Exception as e:
            raise RuntimeError(f"Error de red: {e}")

# ── PROMPTS ──────────────────────────────────────────────
SYSTEM_BASE = """Eres un estudiante universitario redactando un ensayo. Tu objetivo es reescribir el texto original para que suene 100% humano, sea coherente y evada los detectores de IA más estrictos (como Pangram o Copyleaks).

INSTRUCCIONES CRÍTICAS (SIGUE TODAS AL PIE DE LA LETRA):
1. MANTÉN LA ESTRUCTURA Y LONGITUD: No unifiques los párrafos. Si hay 3 párrafos, devuelve 3 párrafos. La cantidad de palabras debe ser casi idéntica al original.
2. FLUIDEZ HUMANA EXTREMA: Escribe oraciones largas, bien conectadas y con un ritmo natural. NO uses frases excesivamente cortas o telegráficas. Las oraciones deben fluir como si estuvieras explicando el tema en voz alta.
3. VOCABULARIO HUMANO LATAM: Usa un español neutro de Latinoamérica. Evita palabras de robot o de manual académico ("sin embargo", "no obstante", "en conclusión", "asimismo", "el presente estudio"). En vez de "constituye", usa "es"; en vez de "posteriormente", usa "después".
4. PERSONA GRAMATICAL: Si el texto original está en primera persona, usa primera persona. Si está en tercera, mantén la tercera persona. Si el original es muy frío, dale un toque de subjetividad (ej. "resulta evidente", "cabe mencionar", "me parece").
5. PUNTUACIÓN NORMAL: Usa comas, puntos y tildes perfectamente (CERO punto y coma). NO uses caracteres invisibles, ni letras rusas, ni trucos de formato. Esto es para que el texto se pueda copiar en Word sin problemas.
6. MICRO-ERROR ORGÁNICO: No busques la perfección robótica. Los humanos a veces hacemos una pequeña redundancia o una frase un poco más larga de lo necesario.
7. DEVUELVE SOLO EL TEXTO FINAL, SIN COMENTARIOS.

Devuelve el texto reescrito exactamente con el mismo número de párrafos y con la misma cantidad de palabras aproximada."""

SYSTEM_PARAPHRASE = """Eres un experto en redacción y paráfrasis. Tu objetivo es reescribir el texto del usuario respetando el nivel de cambio solicitado.

REGLAS CRÍTICAS:
1. PROHIBIDO USAR GUIONES LARGOS (—) o punto y coma (;).
2. MANTÉN LA PUNTUACIÓN original (comas, puntos).
3. CONSERVA EL SENTIDO. No cambies términos clave, técnicos, científicos ni nombres propios (ej. "ecosistema", "ADN", "Amazonas"). 
4. NO expliques nada, NO saludes, devuelve ÚNICAMENTE el texto final reescrito.
"""

def humanizar_texto(texto):
    reemplazos = {
        "sin embargo": "pero", "no obstante": "aun así", "en conclusión": "en resumen",
        "asimismo": "también", "cabe destacar": "hay que notar",
        "en la actualidad": "hoy", "resulta fundamental": "es clave", "por lo tanto": "así que",
        "en consecuencia": "por eso", "adicionalmente": "además", "con el fin de": "para",
        "posteriormente": "después", "constituye": "es", "realiza": "hace"
    }
    for k, v in reemplazos.items():
        texto = re.sub(r'(?i)\b' + k + r'\b', v, texto)
    texto = re.sub(r'[ \t]+', ' ', texto)
    texto = re.sub(r'[ \t]+([,.;:!?])', r'\1', texto)
    texto = re.sub(r'([,.;:!?])(?=[a-zA-Z])', r'\1 ', texto)
    texto = re.sub(r',+', ',', texto)
    texto = re.sub(r'\.+', '.', texto)
    texto = re.sub(r'\n{3,}', '\n\n', texto)
    return texto.strip()

def capitalizar_frases(texto):
    parrafos = texto.split('\n\n')
    parrafos_cap = []
    for p in parrafos:
        if p.strip():
            p = re.sub(r'^([a-záéíóúñ])', lambda m: m.group(1).upper(), p.strip())
        parrafos_cap.append(p)
    texto = '\n\n'.join(parrafos_cap)
    texto = re.sub(r'([.!?]\s+)([a-záéíóúñ])', lambda m: m.group(1) + m.group(2).upper(), texto)
    return texto

# ── DATACLASS ────────────────────────────────────────────
@dataclass
class AnalisisTexto:
    total_palabras: int = 0
    total_frases: int = 0
    total_parrafos: int = 0
    longitud_media_frase: float = 0.0
    desviacion_frase: float = 0.0
    burstiness: float = 0.0
    riqueza_lexica: float = 0.0
    hapax_ratio: float = 0.0
    diversidad_bigramas: float = 0.0
    ratio_stopwords: float = 0.0
    puntuacion_por_1000: float = 0.0
    ratio_comas: float = 0.0
    ratio_conectores: float = 0.0
    palabras_repetidas_top: list = field(default_factory=list)
    entropy_palabras: float = 0.0
    entropy_frases: float = 0.0
    flesch_reading_ease: float = 0.0
    flesch_kincaid_grade: float = 0.0
    gunning_fog: float = 0.0
    score_burstiness: float = 0.0
    score_lexico: float = 0.0
    score_conectores: float = 0.0
    score_entropia: float = 0.0
    score_repetitividad: float = 0.0
    score_puntuacion: float = 0.0
    score_parrafos: float = 0.0
    score_vocabulario: float = 0.0
    score_sintaxis: float = 0.0
    score_obfuscacion: float = 0.0
    score_entidades: float = 0.0
    probabilidad_ia: float = 0.0
    veredicto: str = ""
    frases_sospechosas: list = field(default_factory=list)
    marcas_ia: list = field(default_factory=list)
    longitudes_frases: list = field(default_factory=list)
    histograma_longitudes: dict = field(default_factory=dict)

CONECTORES_IA = [
    "sin embargo", "no obstante", "en conclusión", "en resumen", "por lo tanto", 
    "por consiguiente", "asimismo", "en este sentido", "cabe destacar", "cabe mencionar",
    "es fundamental", "es crucial", "es importante", "juega un papel", "en el ámbito",
    "en el contexto", "en la actualidad", "a través de", "con el fin de", "de igual manera",
    "en definitiva", "en última instancia", "dicho esto", "vale la pena señalar",
    "however", "therefore", "furthermore", "moreover", "in conclusion", "in summary", 
    "consequently", "on the other hand", "in addition", "additionally", "as a result", 
    "notably", "ultimately", "overall", "that being said", "it is worth noting", 
    "plays a (crucial|vital|key) role", "navigating the", "delve into", "in today's"
]

PALABRAS_IA = [
    "tapestry", "realm", "landscape", "multifaceted", "crucial", "pivotal", "testament", 
    "seamless", "robust", "comprehensive", "paradigm", "synergy", "underscores", 
    "leverage", "transformative", "unparalleled", "intricate", "holistic",
    "crucial", "multifacético", "panorama", "ámbito", "sinergia", "paradigma", 
    "subraya", "fundamental", "integral", "robusto", "fluido", "transformador", 
    "sin precedentes", "intrincado", "holístico", "vertiginoso"
]

MARCAS_IA_REGEX = [
    (r"\b(en conclusión|en resumen|en definitiva|en última instancia)\b", "Cierre formulaico (ES)"),
    (r"\b(es importante (destacar|mencionar|señalar)|cabe (destacar|mencionar))\b", "Muletilla de énfasis (ES)"),
    (r"\b(en la (actualidad|era digital|sociedad actual)|en el mundo actual)\b", "Apertura genérica (ES)"),
    (r"\b(juega un papel (crucial|fundamental|clave)|desempeña un papel)\b", "Cliché funcional (ES)"),
    (r"\b(a través de)\b", "Conector de manual (ES)"),
    (r"\b(no solo .{0,40} sino también)\b", "Estructura binaria (ES)"),
    (r"\b(por un lado .{0,80} por otro lado)\b", "Estructura binaria (ES)"),
    (r"\b(in conclusion|to sum up|overall|ultimately)\b", "Cierre formulaico (EN)"),
    (r"\b(it is (important|crucial) to (note|mention)|it is worth noting)\b", "Muletilla de énfasis (EN)"),
    (r"\b(in today's (world|society|digital age)|in the ever-evolving)\b", "Apertura genérica (EN)"),
    (r"\b(plays a (crucial|vital|key|pivotal) role)\b", "Cliché funcional (EN)"),
    (r"\b(not only .{0,40} but also)\b", "Estructura binaria (EN)"),
    (r"\b(on one hand .{0,80} on the other hand)\b", "Estructura binaria (EN)"),
    (r"\b(delve into|delving into)\b", "Palabra de IA (EN)"),
    (r"\b(a testament to)\b", "Cliché de IA (EN)"),
    (r"\b(navigating the)\b", "Cliché de IA (EN)")
]

def _entropy(c):
    t = sum(c.values())
    return -sum((v/t)*math.log2(v/t) for v in c.values() if v > 0) if t else 0.0

def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))

def resaltar_cambios(original, parafraseado):
    tokens_orig = re.findall(r'\S+|\s+', original)
    tokens_para = re.findall(r'\S+|\s+', parafraseado)
    matcher = difflib.SequenceMatcher(None, tokens_orig, tokens_para)
    resultado = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            resultado.extend(tokens_para[j1:j2])
        elif tag in ('replace', 'insert'):
            for w in tokens_para[j1:j2]:
                if w.isspace():
                    resultado.append(w)
                elif re.match(r'^[^\w\s]+$', w):
                    resultado.append(w)
                else:
                    resultado.append(f'<mark class="word-changed">{html.escape(w)}</mark>')
    return "".join(resultado)

def parafrasear_por_porcentaje(texto, level, temperature=0.7):
    instrucciones = {
        "low": "Haz una paráfrasis MUY SUTIL. Cambia alrededor del 5% de todo el texto. Reemplaza solo algunas palabras por sinónimos. NO cambies la estructura de las oraciones.",
        "mid": "Haz una paráfrasis MODERADA. Cambia alrededor del 20% de todo el texto. Cambia palabras y algunas estructuras de oraciones, pero mantén el mismo tono y la misma longitud.",
        "high": "Haz una REESCRITURA PROFUNDA. Cambia alrededor del 70% de todo el texto. Cambia la estructura de las oraciones, mejora la fluidez, usa sinónimos precisos, pero mantén intacto el significado original y los términos técnicos."
    }
    instruccion = instrucciones.get(level, instrucciones["mid"])
    prompt_user = f"""Instrucción de nivel: {instruccion}

Texto original a parafrasear:
{texto}

Devuelve únicamente el texto final parafraseado, manteniendo los párrafos."""
    texto_nuevo = call_groq(SYSTEM_PARAPHRASE, prompt_user, temperature=temperature)
    texto_nuevo = humanizar_texto(texto_nuevo)
    texto_nuevo = capitalizar_frases(texto_nuevo)
    return resaltar_cambios(texto, texto_nuevo)

def analizar_texto(texto: str) -> AnalisisTexto:
    a = AnalisisTexto()
    texto = (texto or "").strip()
    if not texto:
        a.veredicto = "Sin texto"; return a
    es_ingles = len(re.findall(r'\b(the|and|is|are|to|of|in|that|it|for|on|with|as)\b', texto.lower())) > (len(texto.split()) * 0.1)
    lang = "english" if es_ingles else "spanish"
    try:
        frases = sent_tokenize(texto, language=lang)
        palabras = [w for w in word_tokenize(texto.lower(), language=lang) if w.isalpha()]
    except:
        frases = re.split(r'(?<=[.!?]) +', texto)
        palabras = [w for w in re.findall(r'\b\w+\b', texto.lower())]
    parrafos = [p for p in re.split(r"\n\s*\n", texto) if p.strip()]
    a.total_palabras = len(palabras); a.total_frases = len(frases); a.total_parrafos = len(parrafos)
    lf = [len([w for w in word_tokenize(f, language=lang) if w.isalpha()]) for f in frases]
    lf = [l for l in lf if l > 0]; a.longitudes_frases = lf
    if lf:
        a.longitud_media_frase = float(np.mean(lf)); a.desviacion_frase = float(np.std(lf))
        m, s = a.longitud_media_frase, a.desviacion_frase
        a.burstiness = (s - m)/(s + m) if (s + m) > 0 else 0.0
    lp = [len([w for w in word_tokenize(p, language=lang) if w.isalpha()]) for p in parrafos]
    lp_validos = [l for l in lp if l > 15]
    ratio_var_parrafos = 1.0
    if len(lp_validos) > 1:
        desviacion_parrafos = float(np.std(lp_validos))
        media_parrafos = float(np.mean(lp_validos))
        ratio_var_parrafos = desviacion_parrafos / media_parrafos if media_parrafos > 0 else 0.0
    bins = {f"{i}-{i+4}": 0 for i in range(0, 100, 5)}
    for l in lf:
        for st in range(0, 100, 5):
            if st <= l < st+5: bins[f"{st}-{st+4}"] += 1; break
    a.histograma_longitudes = bins
    wc = Counter(palabras) if palabras else Counter()
    if palabras:
        a.riqueza_lexica = len(set(palabras)) / len(palabras)
        a.hapax_ratio = sum(1 for _,c in wc.items() if c == 1) / len(palabras)
        a.entropy_palabras = _entropy(wc)
        a.palabras_repetidas_top = wc.most_common(15)
        big = list(zip(palabras, palabras[1:]))
        if big: a.diversidad_bigramas = len(Counter(big))/len(big)
        try: sw = set(stopwords.words(lang))
        except: sw = set()
        a.ratio_stopwords = sum(1 for w in palabras if w in sw)/len(palabras)
    fn = [re.sub(r"\s+"," ",f.lower().strip()) for f in frases]
    a.entropy_frases = _entropy(Counter(fn))
    tc = len(texto)
    ratio_dashes = 0
    if tc > 0:
        a.puntuacion_por_1000 = sum(texto.count(p) for p in ".,;:!?—–")/tc*1000
        a.ratio_comas = texto.count(",")/tc
        dashes_colons = texto.count("—") + texto.count("–") + texto.count(":")
        ratio_dashes = dashes_colons / max(1, tc) * 1000
    low = texto.lower()
    a.ratio_conectores = sum(low.count(c) for c in CONECTORES_IA)/max(1,a.total_palabras)*100
    conteo_palabras_ia = sum(low.count(w) for w in PALABRAS_IA)
    ratio_palabras_ia = conteo_palabras_ia / max(1, a.total_palabras) * 100
    try:
        a.flesch_reading_ease = float(textstat.flesch_reading_ease(texto))
        a.flesch_kincaid_grade = float(textstat.flesch_kincaid_grade(texto))
        a.gunning_fog = float(textstat.gunning_fog(texto))
    except: pass
    a.score_burstiness = _clamp((0.20 - a.burstiness) / 0.20)
    a.score_lexico = _clamp((0.35 - a.riqueza_lexica) / 0.15)
    a.score_conectores = _clamp((a.ratio_conectores - 1.5) / 2.0)
    a.score_entropia = _clamp((5.0 - a.entropy_palabras) / 2.0)
    a.score_repetitividad = _clamp((0.75 - a.diversidad_bigramas) / 0.20)
    a.score_puntuacion = _clamp((ratio_dashes - 1.0) / 2.0)
    a.score_parrafos = 1.0 if (len(lp_validos) >= 4 and ratio_var_parrafos < 0.25) else 0.0
    a.score_vocabulario = _clamp((ratio_palabras_ia - 0.1) / 0.8)
    frases_largas = sum(1 for l in lf if l > 35)
    a.score_sintaxis = _clamp(frases_largas / max(1, len(lf)))
    top_word_count = wc.most_common(1)[0][1] if palabras else 0
    ratio_entidades = top_word_count / max(1, len(palabras))
    a.score_entidades = _clamp((ratio_entidades - 0.03) / 0.05)
    invisibles = len(re.findall(r'[\u200B-\u200D\uFEFF\u00AD]', texto))
    cirilicos = len(re.findall(r'[\u0400-\u04FF]', texto))
    a.score_obfuscacion = 1.0 if (invisibles + cirilicos) > 0 else 0.0
    if lang == "english":
        regex_voz = r'\b(I|we|my|our|me|you|your|I\'m|don\'t|can\'t|isn\'t|won\'t|hope|feel|think|guess|actually|really|pretty|stuff|things)\b'
    else:
        regex_voz = r'\b(yo|nosotros|mi|nuestro|me|te|tu|creo|pienso|siento|espero|la verdad|quizás|tal vez|bastante|muy|cosa|cosas|un montón|chido|padre|bueno|malo)\b'
    voz_humana = len(re.findall(regex_voz, low, flags=re.IGNORECASE))
    ratio_voz_humana = voz_humana / max(1, a.total_palabras) * 100
    bonus_humano = _clamp((ratio_voz_humana - 0.5) / 2.0)
    a.probabilidad_ia = _clamp(
        0.20 * a.score_burstiness +
        0.20 * a.score_conectores +
        0.15 * a.score_parrafos +
        0.15 * a.score_vocabulario +
        0.10 * a.score_puntuacion +
        0.10 * a.score_sintaxis +
        0.10 * a.score_repetitividad
    ) * 100
    if a.score_parrafos > 0.5 and a.score_conectores > 0.5:
        a.probabilidad_ia = min(99.9, a.probabilidad_ia * 1.3)
    if bonus_humano > 0.3:
        a.probabilidad_ia = max(1.0, a.probabilidad_ia - (bonus_humano * 30))
    if a.score_obfuscacion > 0.5:
        a.probabilidad_ia = min(99.9, a.probabilidad_ia + 40)
    if   a.probabilidad_ia >= 75: a.veredicto = "MUY PROBABLE: generado por IA"
    elif a.probabilidad_ia >= 50: a.veredicto = "PROBABLE: fuertemente asistido por IA"
    elif a.probabilidad_ia >= 30: a.veredicto = "INCIERTO: señales mixtas"
    elif a.probabilidad_ia >= 15: a.veredicto = "POCO PROBABLE: mayormente humano"
    else:                         a.veredicto = "HUMANO: no se detecta patrón de IA"
    sos = []
    for f in frases:
        fl = f.lower()
        h = sum(1 for c in CONECTORES_IA if c in fl)
        wc2 = len([w for w in word_tokenize(f, language=lang) if w.isalpha()])
        empieza_conector = any(fl.startswith(c) for c in CONECTORES_IA)
        if (h >= 1 or empieza_conector) and wc2 >= 15:
            sos.append({"frase": f.strip(), "conectores": h + (1 if empieza_conector else 0), "palabras": wc2})
    sos.sort(key=lambda x: (-x["conectores"], -x["palabras"])); a.frases_sospechosas = sos[:10]
    marcas = []
    for pat, et in MARCAS_IA_REGEX:
        for m in re.finditer(pat, low):
            marcas.append({"tipo": et, "fragmento": texto[m.start():m.end()]})
            if len(marcas) >= 20: break
        if len(marcas) >= 20: break
    a.marcas_ia = marcas
    return a

# ── GENERADOR DE PDF ─────────────────────────────────────
def _score_bar(score, w=400, h=28):
    d = Drawing(w, h)
    d.add(Rect(0, 8, w, 14, fillColor=colors.HexColor("#e5e7eb"), strokeColor=None))
    fw = w*(score/100.0)
    color = colors.HexColor("#22c55e") if score < 35 else (colors.HexColor("#eab308") if score < 60 else colors.HexColor("#ef4444"))
    d.add(Rect(0, 8, fw, 14, fillColor=color, strokeColor=None))
    d.add(String(w/2, 1, f"{score:.1f}% probabilidad IA", textAnchor="middle", fontSize=9))
    return d

def _bar_chart(data, labels):
    d = Drawing(400, 180); c = VerticalBarChart()
    c.x, c.y, c.height, c.width = 40, 30, 120, 330
    c.data = [data]; c.valueAxis.valueMin = 0
    c.valueAxis.valueMax = (max(data)*1.2) if data and max(data) > 0 else 1
    c.categoryAxis.categoryNames = labels; c.categoryAxis.labels.fontSize = 7
    c.categoryAxis.labels.angle = 45; c.categoryAxis.labels.dx = -5
    c.bars[0].fillColor = colors.HexColor("#4a90e2"); d.add(c); return d

def generar_pdf(analisis: AnalisisTexto, texto_original: str, nombre_archivo: str, salida):
    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], fontSize=22, textColor=colors.HexColor("#1f2937"), spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#4a90e2"), spaceBefore=14, spaceAfter=6)
    body = styles["BodyText"]
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#6b7280"))
    doc = SimpleDocTemplate(salida, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm, title="Reporte de Detección de IA")
    s = []
    s.append(Paragraph("Reporte de Detección de IA", title))
    s.append(Paragraph(f"Archivo: <b>{nombre_archivo}</b>", body))
    s.append(Paragraph(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body))
    s.append(Paragraph(f"Palabras: <b>{analisis.total_palabras}</b> | Frases: <b>{analisis.total_frases}</b> | Párrafos: <b>{analisis.total_parrafos}</b>", body))
    s.append(Spacer(1, 14))
    vtab = Table([[Paragraph("<b>VEREDICTO</b>", body)], [Paragraph(f"<font size=16 color='#1f2937'><b>{analisis.veredicto}</b></font>", body)]], colWidths=[17*cm])
    vtab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#f3f4f6")),("BOX",(0,0),(-1,-1),1,colors.HexColor("#d1d5db")),("ALIGN",(0,0),(-1,-1),"CENTER"),("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10)]))
    s.append(vtab); s.append(Spacer(1,10))
    s.append(_score_bar(analisis.probabilidad_ia)); s.append(Spacer(1,10))
    s.append(Paragraph("Métricas de análisis", h2))
    def _f(v): return f"{v:.4f}" if isinstance(v,float) else str(v)
    dm = [["Métrica","Valor","Interpretación"],["Longitud media frase", f"{analisis.longitud_media_frase:.2f}", "Uniforme si IA"],["Desv. estándar frase", f"{analisis.desviacion_frase:.2f}", "Baja = IA"],["Burstiness", _f(analisis.burstiness), "Humano > 0"],["Riqueza léxica", _f(analisis.riqueza_lexica), "Baja = IA"],["Hapax ratio", _f(analisis.hapax_ratio), "Bajo = IA"],["Div. bigramas", _f(analisis.diversidad_bigramas), "Baja = IA"],["Entropía palabras", _f(analisis.entropy_palabras), "Baja = IA"],["Entropía frases", _f(analisis.entropy_frases), "Baja = IA"],["Ratio stopwords", _f(analisis.ratio_stopwords), "Contexto"],["Conectores IA/100p", f"{analisis.ratio_conectores:.2f}", "Alto = IA"],["Puntuación/1000c", f"{analisis.puntuacion_por_1000:.2f}", "Contexto"],["Flesch Reading", f"{analisis.flesch_reading_ease:.2f}", "Legibilidad"],["Flesch-Kincaid", f"{analisis.flesch_kincaid_grade:.2f}", "Nivel"],["Gunning Fog", f"{analisis.gunning_fog:.2f}", "Complejidad"]]
    t = Table(dm, colWidths=[6.5*cm,4.5*cm,6*cm])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#4a90e2")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#d1d5db")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f9fafb")])]))
    s.append(t); s.append(Spacer(1,12))
    s.append(Paragraph("Desglose de puntuaciones (0=humano, 100=IA)", h2))
    sc = [["Señal","Score","Peso"],["Burstiness", f"{analisis.score_burstiness*100:.1f}", "20%"],["Conectores", f"{analisis.score_conectores*100:.1f}", "20%"],["Párrafos Uniformes", f"{analisis.score_parrafos*100:.1f}", "15%"],["Vocabulario IA", f"{analisis.score_vocabulario*100:.1f}", "15%"],["Puntuación (Em-dash)", f"{analisis.score_puntuacion*100:.1f}", "10%"],["Sintaxis (Frases Largas)", f"{analisis.score_sintaxis*100:.1f}", "10%"],["Repetitividad", f"{analisis.score_repetitividad*100:.1f}", "10%"],["Entropía", f"{analisis.score_entropia*100:.1f}", "0% (Referencia)"],["Redundancia Entidades", f"{analisis.score_entidades*100:.1f}", "0% (Referencia)"],["Obfuscación (Trampa)", f"{analisis.score_obfuscacion*100:.1f}", "Penalización"]]
    t2 = Table(sc, colWidths=[7*cm,5*cm,5*cm])
    t2.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1f2937")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#d1d5db")),("ALIGN",(1,0),(-1,-1),"CENTER"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f9fafb")])]))
    s.append(t2); s.append(Spacer(1,12))
    if analisis.histograma_longitudes:
        s.append(Paragraph("Distribución de longitud de frases", h2))
        s.append(_bar_chart(list(analisis.histograma_longitudes.values()), list(analisis.histograma_longitudes.keys()))); s.append(Spacer(1,10))
    s.append(PageBreak())
    s.append(Paragraph("Frases sospechosas", h2))
    if analisis.frases_sospechosas:
        for i, fs in enumerate(analisis.frases_sospechosas, 1):
            fr = fs['frase'][:400] + ('...' if len(fs['frase']) > 400 else '')
            s.append(Paragraph(f"<b>{i}.</b> [{fs['conectores']} conectores, {fs['palabras']} palabras] <i>{fr}</i>", body)); s.append(Spacer(1,4))
    else: s.append(Paragraph("Sin frases sospechosas.", body))
    s.append(Spacer(1,12))
    s.append(Paragraph("Marcas de IA detectadas", h2))
    if analisis.marcas_ia:
        for m in analisis.marcas_ia: s.append(Paragraph(f"• <b>{m['tipo']}</b>: <i>\"{m['fragmento']}\"</i>", body))
    else: s.append(Paragraph("Sin marcas formulaicas.", body))
    s.append(Spacer(1,12))
    s.append(Paragraph("Palabras más repetidas", h2))
    if analisis.palabras_repetidas_top:
        r = [["Palabra","Apariciones"]] + [[w,str(c)] for w,c in analisis.palabras_repetidas_top]
        t3 = Table(r, colWidths=[10*cm,5*cm])
        t3.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#4a90e2")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#d1d5db")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f9fafb")])]))
        s.append(t3)
    s.append(Spacer(1,20))
    s.append(Paragraph("<i>Nota: este análisis es probabilístico y orientativo. Ningún detector es infalible.</i>", small))
    doc.build(s)

# ── FLASK APP ────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def serve_index():
    if HTML_FILE.exists():
        return send_file(HTML_FILE)
    return jsonify({"error": "HTML no encontrado"}), 404

@app.route("/rewrite", methods=["POST"])
def rewrite_endpoint():
    payload = request.get_json() or {}
    text = payload.get("text", "").strip()
    if not text: return jsonify({"error": "Texto vacio"}), 400
    level = payload.get("level", "mid")
    level_hint = {"low": "Haz cambios mínimos. Corrige ortografía.","mid": "Parafrasea el texto manteniendo el sentido original.","high": "REESCRITURA PROFUNDA: Aplica todas las reglas de estilo humano. Usa vocabulario LATAM, no cortes oraciones, mantén los párrafos y la longitud exacta."}.get(level, "")
    user = f"Nivel de reescritura: {level}. {level_hint}\n\nTexto original:\n{text}"
    try:
        result = humanizar_texto(call_groq(SYSTEM_BASE, user, temperature=0.95))
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/generate", methods=["POST"])
def generate_endpoint():
    payload = request.get_json() or {}
    idea = payload.get("idea", "").strip()
    if not idea: return jsonify({"error": "Idea vacia"}), 400
    try:
        result = humanizar_texto(call_groq(SYSTEM_BASE, f"Genera un texto sobre: {idea}.", temperature=0.9))
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/paraphrase", methods=["POST"])
def paraphrase_endpoint():
    payload = request.get_json() or {}
    text = payload.get("text", "").strip()
    if not text: return jsonify({"error": "Texto vacío"}), 400
    if len(text.split()) > 2500: return jsonify({"error": "Máximo 2500 palabras"}), 400
    level = payload.get("level", "mid")
    try:
        texto_resaltado = parafrasear_por_porcentaje(text, level, temperature=0.7)
        return jsonify({"ok": True, "result": texto_resaltado})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/detect", methods=["POST"])
def detect_endpoint():
    payload = request.get_json() or {}
    text = payload.get("text", "").strip()
    if not text: return jsonify({"error": "Texto vacío"}), 400
    if len(text.split()) > 10000: return jsonify({"error": "Máximo 10000 palabras"}), 400
    try:
        analisis = analizar_texto(text)
        pdf_buffer = io.BytesIO()
        generar_pdf(analisis, text, "texto_analizado.txt", pdf_buffer)
        pdf_buffer.seek(0)
        pdf_b64 = base64.b64encode(pdf_buffer.getvalue()).decode("utf-8")
        result = asdict(analisis)
        result.pop("longitudes_frases", None)
        result.pop("histograma_longitudes", None)
        result["palabras_repetidas_top"] = [list(x) for x in result["palabras_repetidas_top"]]
        result["pdf_base64"] = pdf_b64
        return jsonify({"ok": True, "analysis": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

import time
import uuid
from supabase import create_client, Client

# Configuración de Supabase (los valores vendrán de Vercel)
SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")

supabase: Client = None
if SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

@app.route("/login", methods=["POST"])
def login_endpoint():
    payload = request.get_json() or {}
    user = payload.get("user", "").strip()
    password = payload.get("pass", "")
    device_id = payload.get("deviceId", "")
    
    # Admin por defecto (hardcodeado para que no te quedes fuera)
    if user == "ericksitopro" and password == "spider33":
        return jsonify({"ok": True, "user": {"user": user, "role": "admin", "expires": 9999999999999, "credits": 999999}})
        
    try:
        response = supabase.table("usuarios").select("*").eq("user_name", user).execute()
        if not response.data:
            return jsonify({"error": "Usuario no existe"}), 401
        
        u = response.data[0]
        
        if u["pass_key"] != password:
            return jsonify({"error": "Clave incorrecta"}), 401
            
        if u["expires_at"] and int(time.time() * 1000) > u["expires_at"]:
            return jsonify({"error": "Tu plan ha expirado"}), 401
            
        # Lógica de un solo dispositivo
        if u["role"] == "user":
            if u["used"] and u["device_id"] != device_id:
                return jsonify({"error": "Esta clave ya fue reclamada en otro dispositivo"}), 403
            elif not u["used"]:
                # Primera vez que se usa: la marcamos como usada y guardamos el dispositivo
                supabase.table("usuarios").update({
                    "used": True, 
                    "device_id": device_id
                }).eq("id", u["id"]).execute()
                
        return jsonify({"ok": True, "user": {
            "user": u["user_name"], 
            "role": u["role"], 
            "expires": u["expires_at"], 
            "credits": u["credits"]
        }})
    except Exception as e:
        return jsonify({"error": f"Error de base de datos: {str(e)}"}), 500


@app.route("/admin_create_key", methods=["POST"])
def admin_create_key():
    payload = request.get_json() or {}
    user = payload.get("user", "").strip()
    role = payload.get("role", "user")
    credits = payload.get("credits", 0)
    duration = payload.get("duration", "30d")
    
    if not user:
        return jsonify({"error": "Falta el nombre de usuario"}), 400
    
    try:
        # Verificar si ya existe
        check = supabase.table("usuarios").select("id").eq("user_name", user).execute()
        if check.data:
            return jsonify({"error": "Ese usuario ya existe"}), 400
            
        # Calcular expiración
        now = int(time.time() * 1000)
        ms = {"1h": 3600000, "2h": 7200000, "4h": 14400000, "1d": 86400000, "30d": 2592000000}.get(duration, 2592000000)
        exp = now + ms
        
        key = 'ERB-' + str(uuid.uuid4())[:8].upper()
        
        supabase.table("usuarios").insert({
            "user_name": user,
            "pass_key": key,
            "role": role,
            "credits": credits,
            "expires_at": exp,
            "used": False,
            "device_id": None
        }).execute()
        
        return jsonify({"ok": True, "key": key, "expires": exp})
    except Exception as e:
        return jsonify({"error": f"Error al crear: {str(e)}"}), 500
# Vercel entrypoint
handler = app

