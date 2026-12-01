"""Parámetros climáticos reales de las 24 pistas de F1.

SOLO parámetros: este módulo no implementa física. La física del
clima (factor de fricción μ según la magnitud de la precipitación,
ruido en los sensores con lluvia) y la paralelización van en el
paquete siguiente; aquí solo están los datos y el muestreo con
semilla. Decisión de Francisco 2026-11-30: cada pista lleva sus
parámetros climáticos reales, muestreados con semilla dentro de
[min, max].

Referencia de magnitud (Francisco 2026-11-30, NO un valor fijo):
la lluvia baja μ a ~0.6–0.7 y la nieve a ~0.3–0.4 en función de la
MAGNITUD de la precipitación (continuo). El paquete siguiente
convertirá ``precipitacion_mm_h`` / ``nieve_mm_h`` en ese factor.

Datos
-----
``lluvia_prob`` es la fracción de días con lluvia ≥ 1 mm en el mes
de la carrera (normales climatológicas 1991–2020 salvo que se
indique otra cosa); ``fuente`` cita la fuente de cada entrada y
``nota`` documenta la derivación del rango de intensidad.

Derivación de la intensidad de lluvia (mm/h)
--------------------------------------------
No hay distribuciones publicadas de intensidad horaria por ciudad,
así que el rango se deriva de lo publicado (precipitación mensual
``P`` y días de lluvia ``D`` del mes de la carrera):

    media_por_dia_lluvioso = P / D          (mm en un día con lluvia)
    intensidad_media_hora  = media_por_dia_lluvioso / duración
    rango_base = [0.25 × intensidad_media, 3 × intensidad_media]

con duración típica del evento de lluvia de 3 h en clima templado,
2 h en chubasco tropical/convectivo (Miami, Singapur, São Paulo,
Ciudad de México) y 1.5 h en chubasco desértico breve (Baréin,
Arabia, Las Vegas, Catar, Abu Dabi). El mínimo del rango es 0.5 mm/h fijo (1.0 mm/h en trópico:
llovizna) aunque 0.25 × intensidad_media sea mayor (p. ej.
Budapest 0.85, Zandvoort 0.72, Madrid 0.56); en esos casos la
``nota`` de la entrada lo indica. El máximo se redondea al entero
más cercano, con dos excepciones documentadas en la ``nota`` de
cada entrada afectada: tope de 5.0 mm/h en los desiertos con P
mensual <= ~10 mm (un chubasco de 8–10 mm/h agotaría el mes
entero en menos de una hora) y máximos de 20–25 mm/h en el
trópico húmedo por los aguaceros convectivos (Miami, Singapur,
São Paulo). Cada entrada anota en ``nota`` su ``P``, su ``D`` y
su media.

Nieve
-----
En el mes de carrera de las 24 sedes no hay nevadas: las carreras
son de marzo a diciembre y ni siquiera Montreal en junio, Spielberg
en junio o Silverstone en julio registran nieve en esos meses. Por
eso ``nieve_min_mm_h`` y ``nieve_max_mm_h`` son 0.0 en las 24
entradas. Los campos existen para una futura sede invernal y para
que el paquete siguiente no tenga que inventar la interfaz.

Viento
------
``viento_min_m_s`` / ``viento_max_m_s`` es el rango del viento base
sostenido (media mensual ± variabilidad típica, WeatherSpark y
normales locales; Bakú es la excepción ventosa, "Ciudad de los
Vientos"). ``viento_direccion_grados`` es la dirección
PREDOMINANTE de la que viene el viento (convención meteorológica:
0 = norte, 90 = este, 180 = sur, 270 = oeste); ``muestra_clima``
la devuelve tal cual, sin muestrear, porque es un parámetro
climático de la sede, no una variable del día.
"""

import numpy as np

#: Claves de las 24 pistas, en orden del calendario 2026.
CLAVES_PISTAS: tuple[str, ...] = (
    "australia",
    "china",
    "japon",
    "barein",
    "arabia",
    "miami",
    "canada",
    "monaco",
    "espana",
    "austria",
    "gran-bretana",
    "belgica",
    "hungria",
    "paises-bajos",
    "italia",
    "madrid",
    "azerbaiyan",
    "singapur",
    "estados-unidos",
    "mexico",
    "brasil",
    "las-vegas",
    "catar",
    "abu-dabi",
)

#: Parámetros climáticos reales por pista. Ver el docstring del
#: módulo para la derivación de cada rango.
CLIMA_PISTAS: dict[str, dict[str, object]] = {
    "australia": {
        "ciudad": "Melbourne",
        "mes": "marzo",
        "lluvia_prob": 0.30,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 5.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 7.0,
        "viento_direccion_grados": 270,
        "fuente": "BOM — Melbourne Airport, normals 1970–2026; climate-data.org",
        "nota": "Marzo ~47 mm en ~9 días ≥1 mm → 5,2 mm/día lluvioso; "
        "intensidad media ≈ 5,2/3 h ≈ 1,7 mm/h; rango [0,25×, 3×].",
    },
    "china": {
        "ciudad": "Shanghái",
        "mes": "marzo",
        "lluvia_prob": 0.35,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 9.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 6.5,
        "viento_direccion_grados": 112,
        "fuente": "climate-data.org — Shanghái (marzo 97 mm, 8 días); ERA5 2020–2024 (99 mm, 11 días)",
        "nota": "Marzo ~97 mm en ~11 días → 8,8 mm/día; "
        "intensidad media ≈ 8,8/3 h ≈ 2,9 mm/h; rango [0,25×, 3×].",
    },
    "japon": {
        "ciudad": "Suzuka",
        "mes": "abril",
        "lluvia_prob": 0.38,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 12.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.5,
        "viento_max_m_s": 5.5,
        "viento_direccion_grados": 315,
        "fuente": "climate-data.org — Suzuka (abril 137 mm, 8 días); JMA Yokkaichi 1991–2020 (153,7 mm)",
        "nota": "Abril ~140 mm en ~11 días → 12,7 mm/día; "
        "intensidad media ≈ 12,7/3 h ≈ 4,2 mm/h; rango [0,25×, 3×].",
    },
    "barein": {
        "ciudad": "Sakhir",
        "mes": "abril",
        "lluvia_prob": 0.05,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 5.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 7.5,
        "viento_direccion_grados": 315,
        "fuente": "UBIMET Weather Portrait Sakhir 2016 (NOAA Bahrain Intl Airport; abril 10 mm, 1,4 días ≥1 mm); WeatherSpark (día húmedo en abril 5%→1%)",
        "nota": "Abril ~10 mm en ~1,4 días → ~7 mm/día; chubasco "
        "desértico breve (~1,5 h) → media ≈ 4,7 mm/h; rango recortado "
        "a [0,5, 5,0] porque el total mensual es diminuto.",
    },
    "arabia": {
        "ciudad": "Yeda",
        "mes": "abril",
        "lluvia_prob": 0.03,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 5.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 6.5,
        "viento_direccion_grados": 315,
        "fuente": "climate-data.org — Yeda (abril 4 mm, 0–1 días); WMO/NOAA NCEI Jeddah KAIA 1991–2020 (1,9 mm; 0,2 días ≥1 mm)",
        "nota": "Abril ~4 mm en ~1 día → ~4 mm/día; chubasco "
        "desértico breve (~1,5 h) → media ≈ 2,7 mm/h; rango recortado a [0,5, 5,0]: 3 × 2,7 = 8,0 mm/h agotaría el mes entero en ~1 h.",
    },
    "miami": {
        "ciudad": "Miami",
        "mes": "mayo",
        "lluvia_prob": 0.35,
        "precip_min_mm_h": 1.0,
        "precip_max_mm_h": 20.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 7.0,
        "viento_direccion_grados": 112,
        "fuente": "climate-data.org — Miami (mayo 165 mm, 9 días); NOAA Miami Intl Airport 1991–2020 (161 mm, 10,8 días)",
        "nota": "Mayo ~160 mm en ~11 días → 14,5 mm/día; chubasco "
        "tropical ~2 h → media ≈ 7,3 mm/h; rango [1,0, 20,0] por los "
        "aguaceros convectivos (máximos diarios registrados >15 mm).",
    },
    "canada": {
        "ciudad": "Montreal",
        "mes": "junio",
        "lluvia_prob": 0.40,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 8.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.5,
        "viento_max_m_s": 6.5,
        "viento_direccion_grados": 247,
        "fuente": "Wikipedia — Template:Montréal–Trudeau weatherbox (ECCC 1991–2020; junio 83,6 mm, 12,9 días de lluvia); UBIMET Montreal 2016 (96,8 mm, 12 días)",
        "nota": "Junio ~95 mm en ~13 días → 7,3 mm/día; "
        "intensidad media ≈ 7,3/3 h ≈ 2,4 mm/h; rango [0,25×, 3×].",
    },
    "monaco": {
        "ciudad": "Mónaco",
        "mes": "mayo",
        "lluvia_prob": 0.20,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 8.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.0,
        "viento_max_m_s": 6.0,
        "viento_direccion_grados": 135,
        "fuente": "UBIMET Weather Portrait Monaco 2016 (mayo 45 mm, 6 días ≥1 mm); climate-data.org — Mónaco (56 mm, 7 días); viento del SE (weatherandclimate.co.uk)",
        "nota": "Mayo ~50 mm en ~6 días → 8,3 mm/día; "
        "intensidad media ≈ 8,3/3 h ≈ 2,8 mm/h; rango [0,25×, 3×].",
    },
    "espana": {
        "ciudad": "Barcelona",
        "mes": "junio",
        "lluvia_prob": 0.15,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 8.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.5,
        "viento_max_m_s": 5.5,
        "viento_direccion_grados": 157,
        "fuente": "AEMET Barcelona Aeropuerto 1991–2020 (junio 26,3 mm, 3,1 días); climate-data.org — Barcelona (37 mm, 4 días)",
        "nota": "Junio ~30 mm en ~4 días → 7,5 mm/día; "
        "intensidad media ≈ 7,5/3 h ≈ 2,5 mm/h; rango [0,25×, 3×].",
    },
    "austria": {
        "ciudad": "Spielberg (Zeltweg)",
        "mes": "junio",
        "lluvia_prob": 0.42,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 9.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.0,
        "viento_max_m_s": 5.0,
        "viento_direccion_grados": 270,
        "fuente": "WeatherSpark — Zeltweg (junio 13,3 días húmedos; ~102 mm en media móvil 31 días); weatherandclimate.co.uk (86 mm, 13 días); weather-and-climate.com (162 mm, 17 días)",
        "nota": "Junio ~118 mm (punto medio del rango publicado 86–162 mm) en ~13 días → 9,1 mm/día; "
        "intensidad media ≈ 9,1/3 h ≈ 3,0 mm/h; rango [0,25×, 3×].",
    },
    "gran-bretana": {
        "ciudad": "Silverstone (Northampton)",
        "mes": "julio",
        "lluvia_prob": 0.28,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 6.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 8.0,
        "viento_direccion_grados": 225,
        "fuente": "Met Office — Northampton, Moulton Park 1991–2020 (julio 51,7 mm, 8,6 días ≥1 mm); climate-data.org — Northampton (67 mm, 9 días)",
        "nota": "Julio ~52 mm en ~8,6 días → 6,0 mm/día; "
        "intensidad media ≈ 6,0/3 h ≈ 2,0 mm/h; rango [0,25×, 3×].",
    },
    "belgica": {
        "ciudad": "Spa-Francorchamps",
        "mes": "julio",
        "lluvia_prob": 0.40,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 9.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 6.5,
        "viento_direccion_grados": 225,
        "fuente": "climate-data.org — Spa (julio 95 mm, 11 días); WeatherSpark — Spa (prob. de día húmedo en julio ~34%)",
        "nota": "Julio ~95 mm en ~11 días → 8,6 mm/día; "
        "intensidad media ≈ 8,6/3 h ≈ 2,9 mm/h; rango [0,25×, 3×].",
    },
    "hungria": {
        "ciudad": "Budapest",
        "mes": "agosto",
        "lluvia_prob": 0.18,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 10.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.0,
        "viento_max_m_s": 5.0,
        "viento_direccion_grados": 315,
        "fuente": "Wikipedia — Climate of Budapest (Pestszentlőrinc 1991–2020: agosto 58,7 mm, 5,3 días; Belterület 1991–2020: 54,2 mm, 5,6 días)",
        "nota": "Agosto ~56 mm en ~5,5 días → 10,3 mm/día; "
        "intensidad media ≈ 10,3/3 h ≈ 3,4 mm/h; rango [0,25×, 3×] "
        "con mínimo fijado en 0,5 mm/h (0,25× = 0,85).",
    },
    "paises-bajos": {
        "ciudad": "Zandvoort",
        "mes": "agosto",
        "lluvia_prob": 0.37,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 9.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.5,
        "viento_max_m_s": 9.0,
        "viento_direccion_grados": 247,
        "fuente": "climate-data.org — Zandvoort (agosto 95 mm, ~11 días); KNMI Schiphol 1991–2020 (99 mm, 11,6 días ≥1 mm)",
        "nota": "Agosto ~99 mm en ~11,6 días (KNMI Schiphol 1991–2020) "
        "→ 8,5 mm/día; intensidad media ≈ 8,5/3 h ≈ 2,8 mm/h; rango "
        "[0,25×, 3×] con mínimo fijado en 0,5 mm/h (0,25× = 0,71). "
        "Viento alto por ser costa del Mar del Norte.",
    },
    "italia": {
        "ciudad": "Monza (Milán)",
        "mes": "septiembre",
        "lluvia_prob": 0.25,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 12.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.0,
        "viento_max_m_s": 4.5,
        "viento_direccion_grados": 90,
        "fuente": "Wikipedia — Template:Milan weatherbox, Linate 1991–2020 (septiembre 73,4 mm, 5,1 días); climate-data.org — Milán (119 mm, 7 días); ERA5 2020–2024 (138 mm, 10,8 días)",
        "nota": "Septiembre ~90 mm (punto medio del rango publicado 73–119 mm) en ~7 días → 12,9 mm/día; "
        "intensidad media ≈ 12,9/3 h ≈ 4,3 mm/h; rango [0,25×, 3×]. "
        "Tormentas de final de verano en el valle del Po.",
    },
    "madrid": {
        "ciudad": "Madrid",
        "mes": "septiembre",
        "lluvia_prob": 0.12,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 7.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.0,
        "viento_max_m_s": 5.0,
        "viento_direccion_grados": 45,
        "fuente": "AEMET Madrid Retiro 1991–2020 (septiembre 23,6 mm, 3,5 días ≥1 mm); 1981–2010 (22 mm, 3,3 días)",
        "nota": "Septiembre ~24 mm en ~3,5 días → 6,7 mm/día; "
        "intensidad media ≈ 6,7/3 h ≈ 2,2 mm/h; rango [0,25×, 3×] "
        "con mínimo fijado en 0,5 mm/h (0,25× = 0,56).",
    },
    "azerbaiyan": {
        "ciudad": "Bakú",
        "mes": "septiembre",
        "lluvia_prob": 0.15,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 4.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 3.0,
        "viento_max_m_s": 11.0,
        "viento_direccion_grados": 0,
        "fuente": "WeatherSpark — Bakú (septiembre ~15 mm; viento medio 12,2 mph ≈ 5,5 m/s, predominante del norte; Khazri)",
        "nota": "Septiembre ~15 mm en ~4 días → 3,8 mm/día; "
        "intensidad media ≈ 3,8/3 h ≈ 1,3 mm/h; rango [0,25×, 3×]. "
        "Viento: la sede más ventosa del calendario (ráfagas "
        "documentadas >25 m/s); el máximo 11 m/s es viento base "
        "sostenido, no ráfaga.",
    },
    "singapur": {
        "ciudad": "Singapur",
        "mes": "octubre",
        "lluvia_prob": 0.55,
        "precip_min_mm_h": 1.0,
        "precip_max_mm_h": 25.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.0,
        "viento_max_m_s": 4.5,
        "viento_direccion_grados": 157,
        "fuente": "MSS Climate of Singapore, Changi 1991–2020 (octubre 168 mm, 15 días); ERA5 2020–2024 (194 mm, ~17 días)",
        "nota": "Octubre ~180 mm en ~16 días → 11,3 mm/día; "
        "chubasco tropical ~2 h → media ≈ 5,6 mm/h; rango [1,0, 25,0] "
        "por los aguaceros de la inter-monzón.",
    },
    "estados-unidos": {
        "ciudad": "Austin",
        "mes": "octubre",
        "lluvia_prob": 0.25,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 14.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.5,
        "viento_max_m_s": 6.5,
        "viento_direccion_grados": 157,
        "fuente": "NOAA NCEI Austin Camp Mabry 1991–2020 (octubre 99 mm, 7 días); climate-data.org — Austin (89 mm, 5 días)",
        "nota": "Octubre ~95 mm en ~7 días → 13,6 mm/día; "
        "intensidad media ≈ 13,6/3 h ≈ 4,5 mm/h; rango [0,25×, 3×] = [1,1, 13,5] redondeado a [0,5, 14,0].",
    },
    "mexico": {
        "ciudad": "Ciudad de México",
        "mes": "octubre",
        "lluvia_prob": 0.35,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 11.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.0,
        "viento_max_m_s": 4.0,
        "viento_direccion_grados": 45,
        "fuente": "SMN Tacubaya 1991–2020 (octubre ~71 mm, ~10 días); climatestotravel (45 mm, 7 días)",
        "nota": "Octubre ~71 mm en ~10 días → 7,1 mm/día; tormenta "
        "de tarde ~2 h → media ≈ 3,5 mm/h; rango [0,25×, 3×] = [0,9, 10,5] redondeado a [0,5, 11,0].",
    },
    "brasil": {
        "ciudad": "São Paulo",
        "mes": "noviembre",
        "lluvia_prob": 0.45,
        "precip_min_mm_h": 1.0,
        "precip_max_mm_h": 20.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.5,
        "viento_max_m_s": 6.0,
        "viento_direccion_grados": 135,
        "fuente": "climate-data.org — São Paulo (noviembre 152 mm, 13 días); climatestotravel (145 mm, 13 días)",
        "nota": "Noviembre ~145 mm en ~13 días → 11,2 mm/día; "
        "chubasco tropical ~2 h → media ≈ 5,6 mm/h; rango [1,0, 20,0].",
    },
    "las-vegas": {
        "ciudad": "Las Vegas",
        "mes": "noviembre",
        "lluvia_prob": 0.06,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 5.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 1.5,
        "viento_max_m_s": 5.5,
        "viento_direccion_grados": 225,
        "fuente": "ERA5/Open-Meteo 2020–2024 (noviembre 5,4 mm, 1,0 días); climate-data.org — Las Vegas (10 mm, 2 días)",
        "nota": "Noviembre ~8 mm en ~2 días → 4 mm/día; chubasco "
        "desértico breve (~1,5 h) → media ≈ 2,7 mm/h; rango recortado a [0,5, 5,0]: 3 × 2,7 = 8,0 mm/h agotaría el mes entero en ~1 h.",
    },
    "catar": {
        "ciudad": "Lusail (Doha)",
        "mes": "noviembre",
        "lluvia_prob": 0.01,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 5.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 7.0,
        "viento_direccion_grados": 315,
        "fuente": "Wikipedia — Doha (NOAA + QMD 1962–2025: noviembre 3,3 mm, 0,2 días ≥1 mm; anual 75,2 mm, clima BWh); climate-data.org — Doha (7 mm, 1 día)",
        "nota": "Noviembre ~5 mm (punto medio del rango publicado "
        "3,3–7 mm) en ~0,2 días ≥1 mm (NOAA + QMD 1962–2025) → "
        "lluvia_prob = 0,2/30 ≈ 0,01; la intensidad usa la magnitud "
        "del chubasco típico (~5 mm en un solo evento, ~1,5 h) → "
        "media ≈ 3,3 mm/h; rango recortado a [0,5, 5,0]: "
        "3 × 3,3 = 10,0 mm/h agotaría el mes entero en ~30 min.",
    },
    "abu-dabi": {
        "ciudad": "Abu Dabi",
        "mes": "diciembre",
        "lluvia_prob": 0.07,
        "precip_min_mm_h": 0.5,
        "precip_max_mm_h": 5.0,
        "nieve_min_mm_h": 0.0,
        "nieve_max_mm_h": 0.0,
        "viento_min_m_s": 2.0,
        "viento_max_m_s": 6.5,
        "viento_direccion_grados": 315,
        "fuente": "NCM Zayed Intl 1982–2025 (diciembre 7,7 mm, 2,1 días ≥0,2 mm; anual 62 mm, clima BWh); climate-data.org — Abu Dabi (6 mm, 1 día)",
        "nota": "Diciembre ~7,7 mm en ~2,1 días (NCM Zayed Intl "
        "1982–2025) → 3,7 mm/día; chubasco desértico breve (~1,5 h) "
        "→ media ≈ 2,4 mm/h; rango recortado a [0,5, 5,0]: "
        "3 × 2,4 = 7,3 mm/h agotaría el mes entero en ~1 h. El NCM "
        "cuenta días ≥0,2 mm (umbral más bajo que el ≥1 mm de la "
        "definición); se adopta 2,1/31 ≈ 0,07 como aproximación.",
    },
}


def muestra_clima(clave: str, semilla: int) -> dict[str, object]:
    """Muestrea el clima de un día de carrera en ``clave``.

    Determinista por semilla: misma ``(clave, semilla)`` → mismo
    dict exacto. La lluvia se decide con ``lluvia_prob``; si llueve,
    la precipitación se muestrea uniforme en
    ``[precip_min_mm_h, precip_max_mm_h]`` y vale 0.0 en seco. La
    nieve se muestrea uniforme en su rango (0.0 en las 24 sedes
    actuales, cuyo mes de carrera no tiene nevadas). El viento base
    se muestrea uniforme en ``[viento_min_m_s, viento_max_m_s]`` y
    la dirección es la predominante de la sede (no se muestrea).

    Args:
        clave: Clave de la pista (una de :data:`CLAVES_PISTAS`).
        semilla: Semilla entera del generador.

    Returns:
        Dict con ``clave``, ``llueve`` (bool),
        ``precipitacion_mm_h``, ``nieve_mm_h``, ``viento_m_s`` y
        ``viento_direccion_grados``.

    Raises:
        KeyError: Si ``clave`` no está en :data:`CLIMA_PISTAS`.
    """
    params = CLIMA_PISTAS[clave]
    rng = np.random.default_rng(semilla)
    llueve = bool(rng.random() < params["lluvia_prob"])
    if llueve:
        precipitacion = float(
            rng.uniform(params["precip_min_mm_h"], params["precip_max_mm_h"])
        )
    else:
        precipitacion = 0.0
    nieve = float(
        rng.uniform(params["nieve_min_mm_h"], params["nieve_max_mm_h"])
    )
    viento = float(rng.uniform(params["viento_min_m_s"], params["viento_max_m_s"]))
    return {
        "clave": clave,
        "llueve": llueve,
        "precipitacion_mm_h": precipitacion,
        "nieve_mm_h": nieve,
        "viento_m_s": viento,
        "viento_direccion_grados": params["viento_direccion_grados"],
    }
